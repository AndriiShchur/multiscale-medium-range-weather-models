from __future__ import annotations

import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .graph_static import load_graph_static


def _parse_ym_from_name(p: Path) -> Tuple[Optional[int], Optional[int]]:
    m = re.search(r"(\d{4})-(\d{2})\.pt$", p.name)
    if not m:
        return None, None
    return int(m.group(1)), int(m.group(2))


def _parse_channel_names(obj: Mapping[str, Any]) -> List[str]:
    ch = obj.get("channel_names")
    if ch is None:
        return []
    if isinstance(ch, torch.Tensor):
        ch = ch.detach().cpu().numpy()
    if isinstance(ch, np.ndarray):
        ch = ch.tolist()
    if isinstance(ch, (bytes, bytearray)):
        ch = ch.decode("utf-8")
    if isinstance(ch, str):
        try:
            parsed = json.loads(ch)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            return [ch]
    if isinstance(ch, (list, tuple)):
        out = []
        for x in ch:
            if isinstance(x, (bytes, bytearray)):
                out.append(x.decode("utf-8"))
            else:
                out.append(str(x))
        return out
    return []


def _safe_torch_load(path: str | Path, map_location: str = "cpu") -> Dict[str, Any]:
    # weights_only=False is intentional because the shard dict stores metadata strings/lists.
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest file not found: {path}")
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in {path} at line {line_no}: {e}") from e
    if not records:
        raise RuntimeError(f"Manifest is empty: {path}")
    return records


def _resolve_manifest_path(
    shards_root: Path,
    manifest_path: Optional[str | Path],
    split: Optional[str],
    window_name: Optional[str],
    index_root: Optional[str | Path] = None,
) -> Optional[Path]:
    if manifest_path is not None:
        p = Path(manifest_path)
        return p if p.is_absolute() else p.resolve() if p.exists() else (Path.cwd() / p)
    if split is not None and window_name is not None:
        idx = Path(index_root) if index_root is not None else shards_root / "index"
        return idx / f"{split}_{window_name}.jsonl"
    return None


def _resolve_shard_path(shards_root: Path, shard_ref: str | Path) -> Path:
    p = Path(shard_ref)
    if p.is_absolute():
        return p
    return shards_root / p


class _LRUShardCache:
    def __init__(self, max_size: int = 2):
        self.max_size = max(1, int(max_size))
        self._cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()

    def get(self, path: str) -> Dict[str, Any]:
        if path in self._cache:
            obj = self._cache.pop(path)
            self._cache[path] = obj
            return obj
        obj = _safe_torch_load(path, map_location="cpu")
        self._cache[path] = obj
        while len(self._cache) > self.max_size:
            self._cache.popitem(last=False)
        return obj


class GraphShardDataset(Dataset):
    """
    Dataset for context-aware graph weather shards.

    New mode, recommended:
      - read samples from JSONL manifests generated in Step 7;
      - each record points to one monthly shard and one valid start index;
      - Tin/Tout come from the manifest, so the same physical shards can serve
        Tout=4, Tout=8, and Tout=40.

    Legacy mode:
      - if no manifest is provided, it falls back to older shards with
        Tin/Tout/sample_starts stored inside each .pt file.

    __getitem__ returns:
      ((x_all, geo, pos2d), y_all)

    Shapes:
      x_all: [Tin,  C, N_mesh]
      y_all: [Tout, C, N_mesh]
      geo:   [4,    N_mesh]
      pos2d: [4,    N_mesh]
    """

    def __init__(
        self,
        shards_root: str | Path,
        static_graph_npz: str | Path,
        manifest_path: Optional[str | Path] = None,
        split: Optional[str] = None,
        window_name: Optional[str] = None,
        index_root: Optional[str | Path] = None,
        years: Optional[Iterable[int]] = None,
        allowed_months: Optional[Sequence[int]] = None,
        force_tin_tout: Optional[Tuple[int, int]] = None,
        dtype_out: str = "float32",
        shuffle_within_file: bool = False,
        cache_size_shards: int = 2,
        return_times: bool = False,
        return_meta: bool = False,
    ):
        super().__init__()
        self.root = Path(shards_root)
        self.static_graph_npz = Path(static_graph_npz)
        self.allowed_months = None if allowed_months is None else {int(m) for m in allowed_months}
        self.years = None if years is None else {int(y) for y in years}
        self.force_tin_tout = force_tin_tout
        self.return_times = bool(return_times)
        self.return_meta = bool(return_meta)

        if dtype_out not in {"float16", "bfloat16", "float32"}:
            raise ValueError("dtype_out must be 'float16', 'bfloat16', or 'float32'.")
        self.dtype_out = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[dtype_out]

        sg = load_graph_static(self.static_graph_npz)
        self.geo = torch.from_numpy(sg["geo"].copy())
        self.pos2d = torch.from_numpy(sg["pos2d"].copy())
        self.N = int(self.geo.shape[1])
        self.edge_index_base = sg["edge_index_base"]
        self.edge_index_horiz = sg["edge_index_horiz"]
        self.graph_tensors = sg["graph_tensors"]
        self.static_meta = sg["meta"]

        self.manifest_path = _resolve_manifest_path(self.root, manifest_path, split, window_name, index_root)
        self.mode = "manifest" if self.manifest_path is not None else "legacy"
        self.entries: List[Dict[str, Any]] = []
        self._file_counts: Dict[str, int] = {}
        self._file_meta: Dict[str, Dict[str, Any]] = {}
        self._cache = _LRUShardCache(cache_size_shards)

        if self.mode == "manifest":
            self._build_entries_from_manifest()
        else:
            self._build_entries_from_legacy_shards(shuffle_within_file=shuffle_within_file)

        if not self.entries:
            raise RuntimeError("No valid dataloader entries were created.")

        first = self._load_shard(self.entries[0]["path"])
        values = first["values"]
        if int(values.shape[-1]) != self.N:
            raise ValueError(f"First shard N={values.shape[-1]} does not match static N={self.N}.")
        self.C = int(values.shape[1])
        self.channel_names = _parse_channel_names(first)
        self.Tin = int(self.entries[0]["tin"])
        self.Tout = int(self.entries[0]["tout"])
        self.split = str(self.entries[0].get("split", split or ""))
        self.window_name = str(window_name or self.entries[0].get("window", ""))

    def _build_entries_from_manifest(self) -> None:
        assert self.manifest_path is not None
        records = _read_jsonl(self.manifest_path)
        for rec in records:
            month_id = str(rec.get("month_id", ""))
            y = int(month_id[:4]) if re.match(r"^\d{4}-\d{2}$", month_id) else None
            m = int(month_id[5:7]) if re.match(r"^\d{4}-\d{2}$", month_id) else None
            if self.years is not None and y is not None and y not in self.years:
                continue
            if self.allowed_months is not None and m is not None and m not in self.allowed_months:
                continue

            shard_ref = rec.get("shard")
            if shard_ref is None:
                raise KeyError(f"Manifest record has no 'shard': {rec}")
            path = _resolve_shard_path(self.root, shard_ref)
            tin = int(rec["tin"])
            tout = int(rec["tout"])
            if self.force_tin_tout is not None:
                f_tin, f_tout = self.force_tin_tout
                if int(f_tin) != tin or int(f_tout) != tout:
                    raise ValueError(
                        "force_tin_tout is incompatible with manifest mode. "
                        f"Manifest has Tin/Tout={tin}/{tout}, requested {f_tin}/{f_tout}. "
                        "Use the matching manifest instead."
                    )
            item = {
                "path": str(path),
                "start": int(rec["start"]),
                "tin": tin,
                "tout": tout,
                "split": str(rec.get("split", "")),
                "month_id": month_id,
                "stride": int(rec.get("stride", 1)),
                "window": self.manifest_path.stem,
            }
            self.entries.append(item)
            self._file_counts[str(path)] = self._file_counts.get(str(path), 0) + 1

    def _build_entries_from_legacy_shards(self, shuffle_within_file: bool = True) -> None:
        files = []
        for p in sorted(self.root.glob("graph_*.pt")):
            y, m = _parse_ym_from_name(p)
            if y is None:
                continue
            if self.years is not None and y not in self.years:
                continue
            if self.allowed_months is not None and m not in self.allowed_months:
                continue
            files.append(p)
        if not files:
            raise FileNotFoundError(f"No graph_YYYY-MM.pt shards found in {self.root}")

        for p in files:
            d = _safe_torch_load(p, map_location="cpu")
            values = d["values"]
            T, C, N = values.shape
            if int(N) != self.N:
                raise ValueError(f"{p.name}: N({N}) != static N({self.N})")

            if {"Tin", "Tout", "sample_starts"}.issubset(set(d.keys())):
                tin = int(d["Tin"])
                tout = int(d["Tout"])
                starts = d["sample_starts"].detach().cpu().numpy().astype(np.int64)
                stride = int(d.get("stride", 1))
            else:
                # Best-effort fallback for modern shards without manifest.
                if self.force_tin_tout is None:
                    tin = int(d.get("tin_max", 2))
                    tout = int(d.get("tout_max", 40))
                else:
                    tin, tout = map(int, self.force_tin_tout)
                core_start = int(d.get("core_start_index", 0))
                core_end = int(d.get("core_end_index", T))
                max_start_exclusive = int(T) - (tin + tout) + 1
                valid_stop = min(core_end, max_start_exclusive)
                if valid_stop <= core_start:
                    starts = np.array([], dtype=np.int64)
                else:
                    starts = np.arange(core_start, valid_stop, 1, dtype=np.int64)
                stride = 1

            if self.force_tin_tout is not None and {"Tin", "Tout", "sample_starts"}.issubset(set(d.keys())):
                tin, tout = map(int, self.force_tin_tout)
                max_start = int(T) - (tin + tout)
                starts = np.arange(0, max_start + 1, 1, dtype=np.int64) if max_start >= 0 else np.array([], dtype=np.int64)

            if shuffle_within_file and len(starts):
                y, m = _parse_ym_from_name(p)
                rng = np.random.default_rng((int(y or 0) * 100) + int(m or 0))
                rng.shuffle(starts)

            for s in starts:
                self.entries.append(
                    {
                        "path": str(p),
                        "start": int(s),
                        "tin": int(tin),
                        "tout": int(tout),
                        "split": str(d.get("split", "")),
                        "month_id": str(d.get("month_id", p.stem.replace("graph_", ""))),
                        "stride": int(stride),
                        "window": "legacy",
                    }
                )
            self._file_counts[str(p)] = int(len(starts))
            self._file_meta[str(p)] = {"T": int(T), "C": int(C), "N": int(N), "Tin": int(tin), "Tout": int(tout), "S": int(len(starts))}

    def _load_shard(self, path: str) -> Dict[str, Any]:
        return self._cache.get(path)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, i: int):
        rec = self.entries[i]
        path = rec["path"]
        s = int(rec["start"])
        tin = int(rec["tin"])
        tout = int(rec["tout"])

        d = self._load_shard(path)
        vals = d["values"]
        T = int(vals.shape[0])
        end = s + tin + tout
        if end > T:
            raise IndexError(f"Sample exceeds shard length: start={s}, Tin={tin}, Tout={tout}, T={T}, shard={path}")

        x_all = vals[s : s + tin].to(dtype=self.dtype_out)
        y_all = vals[s + tin : end].to(dtype=self.dtype_out)
        geo = self.geo.to(dtype=self.dtype_out)
        pos2d = self.pos2d.to(dtype=self.dtype_out)

        out = ((x_all, geo, pos2d), y_all)

        if self.return_times or self.return_meta:
            extra: Dict[str, Any] = {}
            if self.return_times and "times_unix" in d:
                extra["x_times_unix"] = d["times_unix"][s : s + tin].clone()
                extra["y_times_unix"] = d["times_unix"][s + tin : end].clone()
            if self.return_meta:
                extra.update(
                    {
                        "path": path,
                        "start": s,
                        "tin": tin,
                        "tout": tout,
                        "split": rec.get("split", ""),
                        "month_id": rec.get("month_id", ""),
                    }
                )
            return out, extra
        return out

    @property
    def file_counts(self) -> Dict[str, int]:
        return dict(self._file_counts)

    @property
    def N_mesh(self) -> int:
        return self.N

    @property
    def n_files(self) -> int:
        return len(self._file_counts)

    def summary(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "samples": len(self),
            "files": self.n_files,
            "Tin": self.Tin,
            "Tout": self.Tout,
            "C": self.C,
            "N_mesh": self.N,
            "dtype_out": str(self.dtype_out).replace("torch.", ""),
        }


GraphManifestDataset = GraphShardDataset
