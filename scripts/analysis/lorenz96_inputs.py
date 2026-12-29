"""Resolve the six archived trajectories without depending on the weather stack."""
import hashlib
import json
import os
from pathlib import Path


def trajectory(repo, seeds):
    repo = Path(repo)
    reference = json.loads((repo / "configs/analysis/lorenz96_reference.json").read_bytes())
    matches = [run for run, row in reference.items() if tuple(row["seeds"]) == tuple(seeds)]
    if len(matches) != 1:
        raise ValueError(f"Expected one reference trajectory for {seeds}")
    run = matches[0]
    root = Path(os.environ.get("ISRA_LORENZ_TRUTH_DIR", repo / "data/lorenz96")).expanduser()
    if not root.is_absolute():
        root = repo / root
    path = (root / run / "truth.npz").resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing {run} input: {path}. Set ISRA_LORENZ_TRUTH_DIR to the folder containing R0–R5.")
    with path.open("rb") as stream:
        actual = hashlib.sha256(stream.read()).hexdigest()
    if actual != reference[run]["sha256"]:
        raise ValueError(f"Wrong trajectory for {run}: SHA-256 mismatch in {path}")
    return path, actual
