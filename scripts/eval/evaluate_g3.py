"""Execute the canonical G3 validation/calibration/test notebook as a CLI."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", choices=["uk", "ukr"], required=True)
    parser.add_argument("--shards-root")
    parser.add_argument("--output-dir")
    for name in ["deterministic", "a1", "a3", "a4"]:
        parser.add_argument("--" + name, help="Checkpoint override for a new training run")
    parser.add_argument("--max-validation-batches", type=int)
    parser.add_argument("--max-test-batches", type=int)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    sys.path.insert(0, str(root / "src"))
    import yaml
    suffix = f"_{args.region}"
    config_path = root / f"configs/eval/g3_long_term_eval{suffix}.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.shards_root:
        cfg["data"]["shards_root"] = str(Path(args.shards_root).resolve())
    for name in ["deterministic", "a1", "a3", "a4"]:
        value = getattr(args, name)
        if value:
            cfg["checkpoints"][name] = str(Path(value).resolve())
    subset = args.max_validation_batches is not None or args.max_test_batches is not None
    for field in ["max_validation_batches", "max_test_batches"]:
        value = getattr(args, field)
        if value is not None:
            if value < 1:
                parser.error("Batch limits must be positive")
            cfg["evaluation"][field] = value
    default = root / "outputs/reproduced" / args.region / ("smoke_g3" if subset else "evaluation_long_term_g3")
    output = Path(args.output_dir).resolve() if args.output_dir else default
    reference = root / "outputs/reference"
    if output == reference or reference in output.parents:
        parser.error("Choose an output directory outside outputs/reference")
    output.mkdir(parents=True, exist_ok=True)
    cfg["outputs"]["root"] = str(output)
    resolved = output / "resolved_evaluation_config.json"
    resolved.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    notebook_name = "12_g3_long_term_evaluation" + ("_ukr" if args.region == "ukr" else "")
    notebook = root / "notebooks" / args.region.upper() / (notebook_name + ".ipynb")
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__", "__evaluation_config__": str(resolved), "display": print}
    for index, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell.get("source", []))
        source = re.sub(r'^CONFIG_PATH = PROJECT_ROOT / .*$', 'CONFIG_PATH = Path(__evaluation_config__)', source, flags=re.M)
        print(f"Executing {notebook.name}: cell {index}", flush=True)
        exec(compile(source, str(notebook) + f":cell-{index}", "exec"), namespace)
    print(f"Completed {'subset' if subset else 'full'} evaluation: {output}")


if __name__ == "__main__":
    main()
