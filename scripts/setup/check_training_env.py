"""Check the supplied training stack, CUDA execution and torch.compile."""
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch
import triton
import torch_scatter
import pytorch_lightning as pl

expected = {"Torch": "2.8.0+cu128", "CUDA": "12.8", "Triton": "3.4.0",
            "Scatter": "2.1.2+pt28cu128", "Lightning": "2.4.0"}
actual = {"Torch": torch.__version__, "CUDA": torch.version.cuda, "Triton": triton.__version__,
          "Scatter": torch_scatter.__version__, "Lightning": pl.__version__}
for key, value in actual.items():
    print(f"{key}: {value}")
    if value != expected[key]:
        raise RuntimeError(f"Expected {key} {expected[key]}, found {value}")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable")
print("GPU:", torch.cuda.get_device_name(0))
f = torch.compile(lambda x: x + 1)
assert f(torch.ones(1)).item() == 2.0
assert f(torch.ones(1, device="cuda")).item() == 2.0
print("Compile test: 2.0 (CPU and CUDA)")
out = Path(__file__).resolve().parents[2] / "outputs/reproduced/environment"
out.mkdir(parents=True, exist_ok=True)
metadata = dict(actual, GPU=torch.cuda.get_device_name(0), Python=sys.version, platform=platform.platform())
(out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
(out / "pip-freeze.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
