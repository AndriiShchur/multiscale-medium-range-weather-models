"""Verify source syntax, regional configuration paths and bundled model assets on CPU."""

from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-only", action="store_true",
                        help="Check the Git checkout including graph and statistics files without external checkpoints.")
    parser.add_argument("--skip-hashes", action="store_true")
    args = parser.parse_args()
    errors = []
    counts = {"python_files": 0, "notebook_code_cells": 0, "hashed_files": 0}
    for region in ("uk", "ukr"):
        cfg = ROOT / f"configs/eval/g3_long_term_eval_{region}.yaml"
        graph = ROOT / f"configs/graph/g1_g2_static_graph_{region}.yaml"
        settings = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        paths = yaml.safe_load(graph.read_text(encoding="utf-8"))["paths"]
        if settings["data"]["static_graph_npz"] != paths["output_npz"]:
            errors.append(f"{region} graph configuration mismatch")
        for key in ("mesh_npz", "static_node_features_npz", "stats_json", "output_npz"):
            if not (ROOT / paths[key]).is_file():
                errors.append(f"Missing input: {paths[key]}")
        ref = json.loads((ROOT / "configs/analysis/isra_reference.json").read_text())[region]
        files = {
            **({} if args.code_only else ref["paths"]),
            "graph": settings["data"]["static_graph_npz"],
            "stats": settings["data"]["stats_npz"],
            "alpha": f"data/stats/{region}/A2_matched.npz",
        }
        hashes = {**ref["hashes"], **{k: ref[k + "_sha256"] for k in ("graph", "stats", "alpha")}}
        if ref["paths"] != settings["checkpoints"]:
            errors.append(f"Checkpoint mismatch for {region}")
        for relative in ref["paths"].values():
            parts = Path(relative).parts
            if (len(parts) != 6 or parts[:2] != ("lightning_logs", region)
                    or not parts[2].endswith("_" + region) or parts[-2:] != ("checkpoints", "last.ckpt")):
                errors.append(f"Invalid checkpoint path: {relative}")
        suffix = "_ukr" if region == "ukr" else ""
        for name in ("g1_smooth_geodesic_mesh", "g1_static_node_features", "g2_remapping_operators"):
            asset = ROOT / "data/graph" / region / f"{name}{suffix}.npz"
            if not asset.is_file():
                errors.append(f"Missing {asset.relative_to(ROOT)}")
            else:
                with asset.open("rb") as handle:
                    if handle.read(4) != b"PK\x03\x04":
                        errors.append(f"Invalid NPZ: {asset.relative_to(ROOT)}. Check Git LFS.")
        for name, relative in files.items():
            asset = ROOT / relative
            if not asset.is_file():
                errors.append(f"Missing {relative}")
            elif not args.skip_hashes:
                counts["hashed_files"] += 1
                if sha(asset) != hashes[name]:
                    errors.append(f"Wrong SHA256 for {relative}. Check Git LFS.")
    for path in (p for folder in ["src", "notebooks", "scripts"] for p in (ROOT / folder).rglob("*")):
        rel = path.relative_to(ROOT)
        if any(part in {"__pycache__", ".ipynb_checkpoints", "isra_lorenz96_outputs"} for part in rel.parts):
            continue
        if path.suffix == ".py":
            source = path.read_text(encoding="utf-8-sig")
            try:
                tree = ast.parse(source, filename=str(rel))
            except SyntaxError as exc:
                errors.append(str(exc))
                continue
            counts["python_files"] += 1
            if rel.parts[0] == "src":
                for node in ast.walk(tree):
                    if not isinstance(node, ast.ImportFrom):
                        continue
                    if node.level:
                        base = path.parent
                        for _ in range(node.level - 1):
                            base = base.parent
                        target = base.joinpath(*(node.module or "").split("."))
                    elif (node.module or "").startswith("meteomesh"):
                        target = ROOT / "src" / Path(*(node.module or "").split("."))
                    else:
                        continue
                    if not target.is_dir() and not target.with_suffix(".py").is_file():
                        errors.append(f"Unresolved internal import in {rel}: {node.module}")
        elif path.suffix == ".ipynb":
            notebook = json.loads(path.read_text(encoding="utf-8-sig"))
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    try:
                        ast.parse("".join(cell.get("source", [])), filename=f"{rel}:cell-{index}")
                    except SyntaxError as exc:
                        errors.append(str(exc))
                    counts["notebook_code_cells"] += 1
    print(json.dumps(dict(status="FAIL" if errors else "PASS",
                          mode="code-only" if args.code_only else "full", **counts, errors=errors), indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
