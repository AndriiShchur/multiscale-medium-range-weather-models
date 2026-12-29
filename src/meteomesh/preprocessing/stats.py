from __future__ import annotations

import calendar

import json

import warnings

from dataclasses import dataclass

from pathlib import Path

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import xarray as xr

import yaml

class Welford1D:
    """Numerically stable streaming mean/std accumulator for arbitrary arrays."""

    def __init__(self) -> None:
        self.count = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, arr: np.ndarray) -> None:
        a = np.asarray(arr).ravel()
        mask = np.isfinite(a)
        n = int(mask.sum())
        if n == 0:
            return

        vals = a[mask].astype(np.float64, copy=False)
        batch_mean = float(vals.mean())
        batch_M2 = float(((vals - batch_mean) ** 2).sum())

        delta = batch_mean - self.mean
        total = self.count + n
        self.mean += delta * n / max(total, 1)
        self.M2 += batch_M2 + (delta ** 2) * self.count * n / max(total, 1)
        self.count = total

    def finalize(self, std_floor: float = 1.0e-6) -> Tuple[float, float, int]:
        if self.count <= 1:
            return float(self.mean), float(std_floor), int(self.count)
        var = self.M2 / (self.count - 1)
        std = float(np.sqrt(max(var, 0.0)))
        return float(self.mean), float(max(std, std_floor)), int(self.count)
