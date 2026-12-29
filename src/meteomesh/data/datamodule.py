from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

try:
    import pytorch_lightning as pl
except Exception:  # pragma: no cover
    pl = None

from .dataset import GraphShardDataset


class PrefetchLoader:
    """CUDA prefetch wrapper with a stable __len__."""

    def __init__(self, loader: DataLoader, device: str = "cuda"):
        self.loader = loader
        self.device = str(device)

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        if self.device.startswith("cuda") and torch.cuda.is_available():
            stream = torch.cuda.Stream()
            cur_in = cur_tgt = None
            has_prev = False
            for (x_all, geo, pos2d), y_all in self.loader:
                with torch.cuda.stream(stream):
                    next_in = (
                        x_all.to(self.device, non_blocking=True),
                        geo.to(self.device, non_blocking=True),
                        pos2d.to(self.device, non_blocking=True),
                    )
                    next_tgt = y_all.to(self.device, non_blocking=True)
                if has_prev:
                    yield cur_in, cur_tgt
                torch.cuda.current_stream().wait_stream(stream)
                cur_in, cur_tgt = next_in, next_tgt
                has_prev = True
            if has_prev:
                yield cur_in, cur_tgt
        else:
            for batch in self.loader:
                yield batch


_BaseLightningDataModule = pl.LightningDataModule if pl is not None else object


class GraphWeatherDataModule(_BaseLightningDataModule):
    """
    Lightning DataModule for context-aware graph weather shards.

    Recommended new usage:

        dm = GraphWeatherDataModule(
            shards_root="data/shards",
            static_graph_npz="data/graph/uk/g1_g2_static_graph.npz",
            train_window="tin2_tout4",
            val_window="tin2_tout4",
            test_window="tin2_tout40",
        )

    The module also keeps backward-compatible arguments such as
    shards_root_train, shards_root_val, years_train, years_val, and
    force_tin_tout for older shards.
    """

    def __init__(
        self,
        shards_root: str | Path = "data/shards",
        static_graph_npz: str | Path = "data/graph/uk/g1_g2_static_graph.npz",
        train_manifest: Optional[str | Path] = None,
        val_manifest: Optional[str | Path] = None,
        test_manifest: Optional[str | Path] = None,
        train_window: str = "tin2_tout4",
        val_window: Optional[str] = None,
        test_window: Optional[str] = "tin2_tout40",
        allowed_months: Optional[Sequence[int]] = None,
        dtype_out: str = "float32",
        batch_size_train: int = 1,
        batch_size_val: int = 1,
        batch_size_test: int = 1,
        num_workers: Optional[int] = None,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        device: str = "cuda",
        cache_size_shards: int = 2,
        # Legacy-compatible arguments.
        shards_root_train: Optional[str | Path] = None,
        shards_root_val: Optional[str | Path] = None,
        shards_root_test: Optional[str | Path] = None,
        years_train: Optional[Iterable[int]] = None,
        years_val: Optional[Iterable[int]] = None,
        years_test: Optional[Iterable[int]] = None,
        force_tin_tout: Optional[Tuple[int, int]] = None,
        shuffle_within_file_train: bool = False,
        shuffle_within_file_val: bool = False,
        shuffle_within_file_test: bool = False,
        dataloader_shuffle_train: bool = True,
        drop_last_train: bool = False,
        # Compatibility aliases used by older/newer training scripts.
        shuffle_train: Optional[bool] = None,
        shuffle_val: Optional[bool] = None,
        shuffle_test: Optional[bool] = None,
        drop_last: Optional[bool] = None,
        **extra_kwargs: Any,
    ):
        if pl is not None:
            super().__init__()
        if extra_kwargs:
            unknown = ", ".join(sorted(extra_kwargs.keys()))
            raise TypeError(f"Unexpected GraphWeatherDataModule arguments: {unknown}")

        if shuffle_train is not None:
            dataloader_shuffle_train = bool(shuffle_train)
        if drop_last is not None:
            drop_last_train = bool(drop_last)

        self.shards_root = Path(shards_root)
        self.static_graph_npz = Path(static_graph_npz)
        self.train_manifest = train_manifest
        self.val_manifest = val_manifest
        self.test_manifest = test_manifest
        self.train_window = train_window
        self.val_window = val_window or train_window
        self.test_window = test_window
        self.allowed_months = allowed_months
        self.dtype_out = dtype_out
        self.bs = {"train": batch_size_train, "val": batch_size_val, "test": batch_size_test}
        self.num_workers = num_workers if num_workers is not None else max((torch.get_num_threads() or 1) - 1, 0)
        self.pin_memory = bool(pin_memory)
        self.persistent_workers = bool(persistent_workers) and self.num_workers > 0
        self.device = device
        self.cache_size_shards = int(cache_size_shards)
        self.force_tin_tout = force_tin_tout
        self.dataloader_shuffle_train = bool(dataloader_shuffle_train)
        self.drop_last_train = bool(drop_last_train)

        self.legacy_roots = {
            "train": Path(shards_root_train) if shards_root_train is not None else None,
            "val": Path(shards_root_val) if shards_root_val is not None else None,
            "test": Path(shards_root_test) if shards_root_test is not None else None,
        }
        self.legacy_years = {"train": years_train, "val": years_val, "test": years_test}
        self.shuffle_within = {
            "train": shuffle_within_file_train,
            "val": shuffle_within_file_val,
            "test": shuffle_within_file_test,
        }

        self._train_ds: Optional[GraphShardDataset] = None
        self._val_ds: Optional[GraphShardDataset] = None
        self._test_ds: Optional[GraphShardDataset] = None

        self.edge_index_base: Optional[torch.Tensor] = None
        self.edge_index_horiz: Optional[torch.Tensor] = None
        self.graph_tensors: Dict[str, torch.Tensor] = {}
        self.N_mesh: Optional[int] = None
        self.C: Optional[int] = None
        self.Tin: Optional[int] = None
        self.Tout: Optional[int] = None
        self.channel_names: list[str] = []

    def _dataset_for_split(self, split: str) -> Optional[GraphShardDataset]:
        if split == "train":
            manifest, window = self.train_manifest, self.train_window
        elif split == "val":
            manifest, window = self.val_manifest, self.val_window
        elif split == "test":
            manifest, window = self.test_manifest, self.test_window
        else:
            raise KeyError(split)

        legacy_root = self.legacy_roots.get(split)
        legacy_years = self.legacy_years.get(split)
        if legacy_root is not None:
            return GraphShardDataset(
                shards_root=legacy_root,
                static_graph_npz=self.static_graph_npz,
                years=legacy_years,
                allowed_months=self.allowed_months,
                force_tin_tout=self.force_tin_tout,
                dtype_out=self.dtype_out,
                shuffle_within_file=self.shuffle_within[split],
                cache_size_shards=self.cache_size_shards,
            )

        if split == "test" and window is None and manifest is None:
            return None

        return GraphShardDataset(
            shards_root=self.shards_root,
            static_graph_npz=self.static_graph_npz,
            manifest_path=manifest,
            split=split,
            window_name=window,
            allowed_months=self.allowed_months,
            dtype_out=self.dtype_out,
            cache_size_shards=self.cache_size_shards,
        )

    def setup(self, stage: Optional[str] = None):
        if stage in (None, "fit"):
            self._train_ds = self._dataset_for_split("train")
            self._val_ds = self._dataset_for_split("val")
            self._set_public_fields(self._train_ds)
        elif stage in ("validate",):
            self._val_ds = self._dataset_for_split("val")
            self._set_public_fields(self._val_ds)
        elif stage in ("test",):
            self._test_ds = self._dataset_for_split("test")
            self._set_public_fields(self._test_ds)
        elif stage in ("predict",):
            self._test_ds = self._dataset_for_split("test")
            self._set_public_fields(self._test_ds)

    def _set_public_fields(self, ds: Optional[GraphShardDataset]) -> None:
        if ds is None:
            return
        self.N_mesh = ds.N_mesh
        self.edge_index_base = ds.edge_index_base
        self.edge_index_horiz = ds.edge_index_horiz
        self.graph_tensors = ds.graph_tensors
        self.C = ds.C
        self.Tin = ds.Tin
        self.Tout = ds.Tout
        self.channel_names = list(ds.channel_names)

    def _make_loader(self, ds: Dataset, bs: int, shuffle: bool, drop_last: bool = False):
        base = DataLoader(
            ds,
            batch_size=bs,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            drop_last=drop_last,
        )
        return PrefetchLoader(base, device=self.device)

    def train_dataloader(self):
        if self._train_ds is None:
            raise RuntimeError("setup('fit') must be called before train_dataloader().")
        return self._make_loader(
            self._train_ds,
            self.bs["train"],
            shuffle=self.dataloader_shuffle_train,
            drop_last=self.drop_last_train,
        )

    def val_dataloader(self):
        if self._val_ds is None:
            raise RuntimeError("setup('fit') or setup('validate') must be called before val_dataloader().")
        return self._make_loader(self._val_ds, self.bs["val"], shuffle=False, drop_last=False)

    def test_dataloader(self):
        if self._test_ds is None:
            self._test_ds = self._dataset_for_split("test")
            self._set_public_fields(self._test_ds)
        if self._test_ds is None:
            raise RuntimeError("No test dataset configured.")
        return self._make_loader(self._test_ds, self.bs["test"], shuffle=False, drop_last=False)

    @property
    def train_samples(self) -> Optional[int]:
        return len(self._train_ds) if self._train_ds is not None else None

    @property
    def val_samples(self) -> Optional[int]:
        return len(self._val_ds) if self._val_ds is not None else None

    @property
    def test_samples(self) -> Optional[int]:
        return len(self._test_ds) if self._test_ds is not None else None

    @property
    def train_steps_per_epoch(self) -> Optional[int]:
        return None if self._train_ds is None else math.ceil(len(self._train_ds) / self.bs["train"])

    @property
    def val_steps(self) -> Optional[int]:
        return None if self._val_ds is None else math.ceil(len(self._val_ds) / self.bs["val"])

    @property
    def test_steps(self) -> Optional[int]:
        return None if self._test_ds is None else math.ceil(len(self._test_ds) / self.bs["test"])

    def summary(self) -> Dict[str, Any]:
        return {
            "train": None if self._train_ds is None else self._train_ds.summary(),
            "val": None if self._val_ds is None else self._val_ds.summary(),
            "test": None if self._test_ds is None else self._test_ds.summary(),
            "N_mesh": self.N_mesh,
            "C": self.C,
            "Tin": self.Tin,
            "Tout": self.Tout,
            "train_steps_per_epoch": self.train_steps_per_epoch,
            "val_steps": self.val_steps,
            "test_steps": self.test_steps,
        }
