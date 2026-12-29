#!/usr/bin/env python
"""
CLI entrypoint for config-driven ERA5 downloads.

Run from repository root:

python scripts/data/download_era5.py --config configs/data/era5_global_1deg.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from meteomesh.preprocessing.download_era5 import main


if __name__ == "__main__":
    raise SystemExit(main())
