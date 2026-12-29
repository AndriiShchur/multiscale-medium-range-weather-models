"""DataModule for the isolated G3 metric-attention experiment."""

from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset

from .datamodule import GraphWeatherDataModule
from .g3_dataset import G3GraphShardDataset


class G3PrefetchLoader:
    """CUDA prefetcher for G3 batches: ``(x, geo, pos2d, metric_static), y``."""

    def __init__(self, loader: DataLoader, device: str = "cuda"):
        self.loader = loader
        self.device = str(device)

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        if self.device.startswith("cuda") and torch.cuda.is_available():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            current_in = current_target = None
            has_current = False
            for (x_all, geo, pos2d, metric_static), y_all in self.loader:
                with torch.cuda.stream(stream):
                    next_in = tuple(
                        value.to(self.device, non_blocking=True)
                        for value in (x_all, geo, pos2d, metric_static)
                    )
                    next_target = y_all.to(self.device, non_blocking=True)
                if has_current:
                    consumer = torch.cuda.current_stream()
                    for value in current_in:
                        value.record_stream(consumer)
                    current_target.record_stream(consumer)
                    yield current_in, current_target
                torch.cuda.current_stream().wait_stream(stream)
                current_in, current_target = next_in, next_target
                has_current = True
            if has_current:
                consumer = torch.cuda.current_stream()
                for value in current_in:
                    value.record_stream(consumer)
                current_target.record_stream(consumer)
                yield current_in, current_target
        else:
            yield from self.loader


class G3GraphWeatherDataModule(GraphWeatherDataModule):
    """Reuse G2 shard manifests while adding G3 metric-static inputs."""

    def __init__(self, *args, include_source_weights: bool = False, cuda_prefetch: bool = True, **kwargs):
        self.include_source_weights = bool(include_source_weights)
        self.cuda_prefetch = bool(cuda_prefetch)
        self.edge_attr_base: Optional[torch.Tensor] = None
        self.metric_node_dim: Optional[int] = None
        self.metric_node_feature_names: list[str] = []
        super().__init__(*args, **kwargs)

    def _dataset_for_split(self, split: str) -> Optional[G3GraphShardDataset]:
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
        common = {
            "static_graph_npz": self.static_graph_npz,
            "allowed_months": self.allowed_months,
            "dtype_out": self.dtype_out,
            "cache_size_shards": self.cache_size_shards,
            "include_source_weights": self.include_source_weights,
        }
        if legacy_root is not None:
            return G3GraphShardDataset(
                shards_root=legacy_root,
                years=legacy_years,
                force_tin_tout=self.force_tin_tout,
                shuffle_within_file=self.shuffle_within[split],
                **common,
            )
        if split == "test" and window is None and manifest is None:
            return None
        return G3GraphShardDataset(
            shards_root=self.shards_root,
            manifest_path=manifest,
            split=split,
            window_name=window,
            **common,
        )

    def _set_public_fields(self, ds: Optional[G3GraphShardDataset]) -> None:
        super()._set_public_fields(ds)
        if ds is None:
            return
        self.edge_attr_base = ds.edge_attr_base
        self.metric_node_dim = int(ds.metric_static.shape[0])
        self.metric_node_feature_names = list(ds.metric_node_feature_names)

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
        return G3PrefetchLoader(base, device=self.device) if self.cuda_prefetch else base


__all__ = ["G3GraphWeatherDataModule", "G3PrefetchLoader"]
