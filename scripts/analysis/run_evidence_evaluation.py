"""Run alpha=1/matched-cap controls, paired-origin losses and GPU cost measurements.

Uses the canonical notebook's setup, strict checkpoint loader and metric class;
reference notebooks, models and historical outputs are never edited.
"""

from __future__ import annotations
import argparse
import atexit
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def parser_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--region", choices=["uk", "ukr"], required=True)
    p.add_argument("--shards-root", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-validation-batches", type=int)
    p.add_argument("--max-test-batches", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--benchmark-repeats", type=int, default=5)
    p.add_argument("--benchmark-warmup", type=int, default=1)
    args = p.parse_args()
    if (args.max_validation_batches or args.max_test_batches) and not args.smoke:
        p.error("Batch limits require --smoke")
    if any(v is not None and v < 1 for v in (args.max_validation_batches, args.max_test_batches)):
        p.error("Batch limits must be positive")
    if args.benchmark_repeats < 1 or args.benchmark_warmup < 0:
        p.error("Invalid benchmark repeats/warmup")
    if args.num_workers is not None and args.num_workers < 0:
        p.error("num-workers must be non-negative")
    return args


def main():
    args = parser_args()
    specification = json.loads((ROOT / "configs/analysis/comparison_protocol.json").read_text())
    source = specification["sources"][args.region.upper()]
    # The preflight is usable even on a machine without the GPU Python stack.
    default_shards = ROOT / ("data/shards_g1_g2" + ("_ukr" if args.region == "ukr" else ""))
    shards = (args.shards_root or default_shards).resolve()
    preflight = dict(
        region=args.region,
        shards_root=str(shards),
        torch_available=importlib.util.find_spec("torch") is not None,
        validation_manifest=(shards / "index/val_tin2_tout40.jsonl").is_file(),
        test_manifest=(shards / "index/test_tin2_tout40.jsonl").is_file(),
        notebook=str(ROOT / source["notebook"]),
        requires="Linux CUDA training environment from repository README",
    )
    dependencies = {
        name: importlib.util.find_spec(name) is not None
        for name in ["numpy", "pandas", "yaml", "scipy", "tqdm", "torch_scatter", "pytorch_lightning"]
    }
    preflight["dependencies"] = dependencies
    preflight["cuda_available"] = False
    if preflight["torch_available"]:
        try:
            import torch

            preflight["cuda_available"] = torch.cuda.is_available()
            preflight["gpu"] = torch.cuda.get_device_name() if preflight["cuda_available"] else None
        except Exception as error:
            preflight["torch_error"] = str(error)
    if dependencies["yaml"]:
        import yaml

        check_cfg = yaml.safe_load((ROOT / source["config"]).read_text())
        files = {
            **check_cfg["checkpoints"],
            "static_graph": check_cfg["data"]["static_graph_npz"],
            "stats": check_cfg["data"]["stats_npz"],
        }
        preflight["missing_model_files"] = [
            str(value) for value in files.values() if not (ROOT / str(value)).is_file()
        ]
    else:
        preflight["missing_model_files"] = ["Configuration could not be checked without PyYAML"]
    preflight["ready"] = (
        all(
            preflight[k]
            for k in ["torch_available", "cuda_available", "validation_manifest", "test_manifest"]
        )
        and all(dependencies.values())
        and not preflight["missing_model_files"]
    )
    print(json.dumps(preflight, indent=2), flush=True)
    if args.preflight:
        return
    if not preflight["ready"]:
        raise SystemExit(
            "Missing prerequisites; provide the G3 validation/test shard root and the configured training environment."
        )
    import numpy as np
    import torch
    import yaml
    from evidence_math import coefficient_policies

    if not torch.cuda.is_available():
        raise SystemExit(
            "This evidence run requires CUDA; do not reinterpret CPU timings as GPU measurements."
        )
    if args.smoke:
        args.max_validation_batches = args.max_validation_batches or 2
        args.max_test_batches = args.max_test_batches or 2
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (
        args.output_dir
        or ROOT / "outputs/controls" / args.region / ("smoke_" if args.smoke else "full_") / stamp
    ).resolve()
    if output == ROOT or output in ROOT.parents or output == ROOT / "outputs":
        raise SystemExit("Use a dedicated run directory, e.g. outputs/controls/run01")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "run_manifest.json").exists():
        raise SystemExit("Choose a new output directory; existing evidence runs are not overwritten.")
    cfg = yaml.safe_load((ROOT / source["config"]).read_text())
    cfg["data"]["shards_root"] = str(shards)
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    cfg["outputs"]["root"] = str(output)
    cfg["evaluation"]["max_validation_batches"] = args.max_validation_batches
    cfg["evaluation"]["max_test_batches"] = args.max_test_batches
    cfg["evaluation"]["validation_sample_stride"] = cfg["evaluation"]["test_sample_stride"] = 1
    resolved = output / "resolved_evaluation_config.json"
    resolved.write_text(json.dumps(cfg, indent=2) + "\n")
    comparisons = [
        ["alpha1_all", "AR"],
        ["A2-global-original", "alpha1_all"],
        ["A2-granular-original", "alpha1_all"],
        ["alpha1_gate_support", "alpha1_all"],
        ["A2-global-original", "AR"],
        ["A2-granular-original", "AR"],
        ["A3", "AR"],
        ["A4", "AR"],
        ["A2-global-matched", "A2-global-original"],
        ["A2-granular-matched", "A2-granular-original"],
        ["alpha1_gate_support", "AR"],
        ["maxblend_matched", "alpha1_gate_support"],
        ["A2-global-matched", "maxblend_matched"],
        ["A2-granular-matched", "maxblend_matched"],
        ["A2-global-matched", "AR"],
        ["A2-granular-matched", "AR"],
        ["A2-granular-matched", "A2-global-matched"],
        ["A3", "A2-global-matched"],
        ["A3", "A2-granular-matched"],
        ["A4", "A2-global-matched"],
        ["A4", "A2-granular-matched"],
        ["A4", "A3"],
        ["A1", "AR"],
    ]
    manifest = dict(
        status="RUNNING",
        experiment=args.region.upper(),
        test_scope="test_subset" if args.smoke else "full_test",
        calibration_scope="validation_subset" if args.smoke else "full_validation",
        started_utc=datetime.now(timezone.utc).isoformat(),
        bootstrap_comparisons=comparisons,
        original_reference_results_replaced=False,
    )

    def save_manifest():
        (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    save_manifest()

    def mark_incomplete():
        if manifest["status"] == "RUNNING":
            manifest.update(status="INCOMPLETE", finished_utc=datetime.now(timezone.utc).isoformat())
            save_manifest()

    atexit.register(mark_incomplete)
    import os

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    nb = json.loads((ROOT / source["notebook"]).read_text(encoding="utf-8"))
    namespace = {"__name__": "__main__", "__evaluation_config__": str(resolved), "display": lambda *x: None}
    # Execute the canonical setup and definitions, excluding historical
    # calibration/test loops and output persistence cells.
    selected = [1, 2, 3, 4, 6, 7, 13]
    expected = {
        1: "from pathlib import Path",
        2: "from contextlib import nullcontext",
        3: "def make_datamodule",
        4: "region_key =",
        6: "def read_checkpoint",
        7: "def prepare_batch",
        13: "class PhysicalMetricAccumulator",
    }
    start = time.perf_counter()
    for index in selected:
        text = "".join(nb["cells"][index]["source"])
        if not text.startswith(expected[index]):
            raise RuntimeError(f"Canonical notebook cell {index} changed; review the evidence adapter")
        text = re.sub(
            r"^CONFIG_PATH = PROJECT_ROOT / .*$",
            "CONFIG_PATH = Path(__evaluation_config__)",
            text,
            flags=re.M,
        )
        exec(compile(text, str(ROOT / source["notebook"]) + f":{index}", "exec"), namespace)
    ns = namespace
    setup_seconds = time.perf_counter() - start
    a1, a3, a4 = ns["a1_model"], ns["a3_model"], ns["a4_model"]
    # Strictly verify the components that must remain frozen in the comparison.
    for label, model in (("A3", a3), ("A4", a4)):
        for component in ("backbone", "anchor_head"):
            left = getattr(a1, component).state_dict()
            right = getattr(model, component).state_dict()
            if left.keys() != right.keys() or any(not torch.equal(left[k], right[k]) for k in left):
                raise RuntimeError(f"{label} {component} differs from A1")
    horizons = list(a1.horizons)
    width = int(a1.predict_window)
    C = int(ns["test_dm"].C)
    if horizons != [8, 16, 24, 32, 40] or width != 2:
        raise RuntimeError("Unexpected correction windows")
    if a3.apply_at_horizons != a4.apply_at_horizons:
        raise RuntimeError("Gate correction support differs")
    for name in ("horizon_max_gate", "channel_max_gate"):
        if not torch.equal(getattr(a3.correction_gate, name), getattr(a4.correction_gate, name)):
            raise RuntimeError("Gate cap mismatch")
    for role, model in (("a3", a3), ("a4", a4)):
        _, hp = ns["read_checkpoint"](ns["checkpoints"][role])
        if sorted(hp["apply_at_horizons"]) != sorted(model.apply_at_horizons):
            raise RuntimeError("Active configuration changes historical checkpoint correction support")
    region_values = ns["region_values"]
    region_masks = [torch.as_tensor(ns["region_id_np"] == r, device=ns["DEVICE"]) for r in region_values]
    cap = a3.correction_gate.horizon_max_gate[:, None] * a3.correction_gate.channel_max_gate[None, :]
    active = torch.tensor([h in a3.apply_at_horizons for h in horizons], device=cap.device)
    cap = cap * active[:, None]
    caps = cap[:, None, :, None].expand(-1, width, -1, len(region_values)).cpu().numpy()
    stats = np.zeros((len(horizons), width, C, len(region_values), 4), dtype=np.float64)
    global_stats = np.zeros(4, dtype=np.float64)

    def sync():
        torch.cuda.synchronize()

    def measured(fn):
        sync()
        begin = time.perf_counter()
        value = fn()
        sync()
        return value, time.perf_counter() - begin

    val_seen = 0
    sync()
    calibration_start = time.perf_counter()
    with torch.inference_mode():
        for batch in ns["val_dm"].val_dataloader():
            if args.max_validation_batches is not None and val_seen >= args.max_validation_batches:
                break
            inputs, target = ns["prepare_batch"](batch)
            anchors, first = ns["a1_anchors_and_first"](inputs)
            raw = ns["rollout_from_a1"](inputs, first, anchors)
            residual = ns["boundary_pairs"](target).float() - ns["boundary_pairs"](raw).float()
            delta = anchors.float() - ns["boundary_pairs"](raw).float()
            global_stats += (
                torch.stack(
                    (
                        residual.square().sum(),
                        (residual * delta).sum(),
                        delta.square().sum(),
                        residual.new_tensor(residual.numel()),
                    )
                )
                .cpu()
                .double()
                .numpy()
            )
            for j, mask in enumerate(region_masks):
                r, d = residual[..., mask], delta[..., mask]
                stats[:, :, :, j, 0] += r.square().sum(dim=(0, 4)).cpu().double().numpy()
                stats[:, :, :, j, 1] += (r * d).sum(dim=(0, 4)).cpu().double().numpy()
                stats[:, :, :, j, 2] += d.square().sum(dim=(0, 4)).cpu().double().numpy()
                stats[:, :, :, j, 3] += r.size(0) * r.size(-1)
            val_seen += 1
            if val_seen % 100 == 0:
                print(f"Calibration {val_seen}", flush=True)
            del inputs, target, anchors, first, raw, residual, delta
    sync()
    calibration_pass_seconds = time.perf_counter() - calibration_start
    if not val_seen:
        raise RuntimeError("No validation samples")
    begin = time.perf_counter()
    policies = coefficient_policies(stats, caps, global_stats)
    solve_seconds = time.perf_counter() - begin
    np.savez_compressed(
        output / "validation_sufficient_statistics.npz",
        table_stats=stats,
        global_stats=global_stats,
        caps=caps,
        original_granular=policies["original_granular"],
        matched_granular=policies["matched_granular"],
        matched_global=policies["matched_global"],
        original_global=policies["original_global"],
        matched_global_alpha=policies["matched_global_alpha"],
    )
    table = []
    for hi, h in enumerate(horizons):
        for wi in range(width):
            for ci, channel in enumerate(ns["channel_names"]):
                for zi, region in enumerate(region_values):
                    table.append(
                        dict(
                            anchor_horizon=h,
                            step=h - width + wi + 1,
                            channel=channel,
                            eval_region_id=region,
                            cap=caps[hi, wi, ci, zi],
                            original_global=policies["original_global"],
                            original_granular=policies["original_granular"][hi, wi, ci, zi],
                            matched_global=policies["matched_global"][hi, wi, ci, zi],
                            matched_granular=policies["matched_granular"][hi, wi, ci, zi],
                            selection_split="validation",
                        )
                    )
    with (output / "alpha_controls.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    def node_table(values):
        values = np.broadcast_to(values, stats.shape[:-1]).copy()
        out = torch.empty((5, 2, C, int(ns["test_dm"].N_mesh)), device=ns["DEVICE"])
        for zi, mask in enumerate(region_masks):
            out[..., mask] = torch.as_tensor(
                values[:, :, :, zi], device=ns["DEVICE"], dtype=out.dtype
            ).unsqueeze(-1)
        return out

    coefficients = {
        "alpha1_all": node_table(np.ones_like(caps)),
        "alpha1_gate_support": node_table(
            np.broadcast_to(active.cpu().numpy()[:, None, None, None], caps.shape)
        ),
        "maxblend_matched": node_table(caps),
        "A2-global-original": node_table(np.full_like(caps, policies["original_global"])),
        "A2-granular-original": node_table(policies["original_granular"]),
        "A2-global-matched": node_table(policies["matched_global"]),
        "A2-granular-matched": node_table(policies["matched_granular"]),
    }
    sync()
    calibration_preparation_seconds = time.perf_counter() - calibration_start
    leadsets = {
        name: specification["lead_sets"][name]
        for name in [
            "full_rollout",
            "anchor_windows",
            "propagated_non_anchor_steps",
            "initial_uncorrected_steps",
        ]
    }
    leadsets["matched_propagated_non_anchor_steps"] = (
        list(range(17, 23)) + list(range(25, 31)) + list(range(33, 39))
    )
    mainvars = specification["main_variables"]
    mainmask = ns["graph_masks"]["subroi_01deg"]
    count_nodes = int(mainmask.sum())
    accumulator = ns["PhysicalMetricAccumulator"]()
    allsteps = list(range(1, 41))
    anchorsteps = ns["anchor_steps"]
    timings = []
    test_seen = 0
    benchmark_inputs = None
    times_cache = {}
    statsfile = gzip.open(output / "per_initialisation.csv.gz", "wt", newline="")
    fields = [
        "experiment",
        "init_unix",
        "sample_id",
        "space",
        "variable",
        "lead_set",
        "method",
        "abs_sum",
        "sq_sum",
        "N",
    ]
    writer = csv.DictWriter(statsfile, fieldnames=fields)
    writer.writeheader()
    sync()
    test_start = time.perf_counter()

    def add(method, prediction, target, steps, origin, sample_id):
        accumulator.update(method, prediction, target, steps)
        physical = prediction.float() * ns["std"] + ns["mean"]
        truth = target.float() * ns["std"] + ns["mean"]
        for variable in mainvars:
            if variable == "tp_raw":
                diff = ns["tp_log_to_physical"](physical[:, :, ns["tp_index"], mainmask]) - ns[
                    "tp_log_to_physical"
                ](truth[:, :, ns["tp_index"], mainmask])
            else:
                index = ns["channel_names"].index(variable)
                diff = physical[:, :, index, mainmask] - truth[:, :, index, mainmask]
            for name, selected_steps in leadsets.items():
                if not set(selected_steps) <= set(steps):
                    continue
                positions = [steps.index(s) for s in selected_steps]
                selected = diff[:, positions].double()
                writer.writerow(
                    dict(
                        experiment=args.region.upper(),
                        init_unix=origin,
                        sample_id=sample_id,
                        space="graph:subroi_01deg",
                        variable=variable,
                        lead_set=name,
                        method=method,
                        abs_sum=selected.abs().sum().item(),
                        sq_sum=selected.square().sum().item(),
                        N=count_nodes * len(positions),
                    )
                )

    try:
        with torch.inference_mode():
            for index, batch in enumerate(ns["test_dm"].test_dataloader()):
                if args.max_test_batches is not None and test_seen >= args.max_test_batches:
                    break
                inputs, target = ns["prepare_batch"](batch)
                if target.size(0) != 1:
                    raise RuntimeError("Per-origin pairing currently requires batch size 1")
                dataset = ns["test_dm"]._test_ds
                entry = dataset.entries[index]
                if entry["path"] not in times_cache:
                    # Read only timestamp pages, without a second resident copy
                    # of a multi-GB weather shard in the parent process.
                    shard = torch.load(entry["path"], map_location="cpu", weights_only=False, mmap=True)
                    if "times_unix" not in shard:
                        raise RuntimeError(
                            "No true forecast timestamps in shard; temporal uncertainty cannot use artificial sample indices"
                        )
                    times_cache[entry["path"]] = shard["times_unix"].cpu().numpy().copy()
                    del shard
                times = times_cache[entry["path"]][entry["start"] : entry["start"] + entry["tin"] + 40]
                if not np.all(np.diff(times) == 21600):
                    raise RuntimeError("The forecast window contains time gaps")
                origin = int(times[entry["tin"] - 1])
                sample_id = f"{entry['month_id']}:{entry['start']}:{origin}"
                if benchmark_inputs is None:
                    benchmark_inputs = tuple(x.clone() for x in inputs)
                (anchors, first), seconds = measured(lambda: ns["a1_anchors_and_first"](inputs))
                timings.append(("shared_anchors_and_first_chunk", seconds))
                raw, seconds = measured(lambda: ns["rollout_from_a1"](inputs, first, anchors))
                timings.append(("AR_conditional_rollout", seconds))
                add("AR", raw, target, allsteps, origin, sample_id)
                del raw
                add(
                    "A1",
                    anchors.reshape(anchors.size(0), -1, anchors.size(3), anchors.size(4)),
                    target.index_select(1, ns["anchor_indices"]),
                    anchorsteps,
                    origin,
                    sample_id,
                )
                for method, alpha in coefficients.items():
                    prediction, seconds = measured(
                        lambda: ns["rollout_from_a1"](inputs, first, anchors, alpha)
                    )
                    timings.append((method + "_conditional_rollout", seconds))
                    add(method, prediction, target, allsteps, origin, sample_id)
                    del prediction
                for method, model in (("A3", a3), ("A4", a4)):

                    def gate_forward():
                        with ns["autocast_context"]():
                            return model(inputs)["y_pred40"]

                    prediction, seconds = measured(gate_forward)
                    timings.append((method + "_full_model", seconds))
                    add(method, prediction, target, allsteps, origin, sample_id)
                    del prediction
                test_seen += 1
                if test_seen % 25 == 0:
                    statsfile.flush()
                    print(f"Test {test_seen}", flush=True)
                del inputs, target, anchors, first
    finally:
        statsfile.close()
    sync()
    test_evaluation_seconds = time.perf_counter() - test_start
    if not test_seen:
        raise RuntimeError("No test samples")
    if test_seen != len(ns["test_dm"]._test_ds) and not args.smoke:
        raise RuntimeError("Full-test run did not cover every forecast origin")
    if val_seen != len(ns["val_dm"]._val_ds) and not args.smoke:
        raise RuntimeError("Full-validation calibration did not cover every forecast origin")
    frame = accumulator.to_frame()
    frame["split"] = "test"
    frame["test_scope"] = manifest["test_scope"]
    frame["mesh_hash"] = ns["mesh_hash"]
    frame["calibration_scope"] = manifest["calibration_scope"]
    frame.to_csv(output / "evidence_all_models_metrics.csv", index=False)

    # Independent end-to-end forward benchmark. No shared-anchor credit is
    # silently assigned to one model. Data transfer and verification are excluded.
    def end_to_end(method):
        if method == "AR":
            state = benchmark_inputs[0]
            chunks = []
            for _ in range(5):
                with ns["autocast_context"]():
                    part = a1.backbone((state, *benchmark_inputs[1:]))
                chunks.append(part)
                state = ns["update_autoregressive_window"](state, part)
            return torch.cat(chunks, dim=1)
        if method in ("A3", "A4"):
            with ns["autocast_context"]():
                return (a3 if method == "A3" else a4)(benchmark_inputs)["y_pred40"]
        anchors, first = ns["a1_anchors_and_first"](benchmark_inputs)
        if method == "A1":
            return anchors
        return ns["rollout_from_a1"](benchmark_inputs, first, anchors, coefficients[method])

    benchmark = []
    with torch.inference_mode():
        for method in ["AR", "A1", *coefficients, "A3", "A4"]:
            for _ in range(args.benchmark_warmup):
                value = end_to_end(method)
                sync()
                del value
            durations = []
            peak = []
            incremental = []
            for _ in range(args.benchmark_repeats):
                sync()
                baseline = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                value, seconds = measured(lambda: end_to_end(method))
                durations.append(seconds)
                peak.append(torch.cuda.max_memory_allocated())
                incremental.append(peak[-1] - baseline)
                del value
            benchmark.append(
                dict(
                    method=method,
                    median_forward_seconds=statistics.median(durations),
                    min_forward_seconds=min(durations),
                    max_forward_seconds=max(durations),
                    repeats=len(durations),
                    warmup=args.benchmark_warmup,
                    max_total_allocated_bytes=max(peak),
                    max_incremental_allocated_bytes=max(incremental),
                    resident_models="A1,A3,A4 and coefficient tables",
                    output_support="10 direct positions" if method == "A1" else "40-step trajectory",
                )
            )
    with (output / "inference_benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(benchmark[0]))
        writer.writeheader()
        writer.writerows(benchmark)
    grouped = {
        name: [seconds for phase, seconds in timings if phase == name]
        for name in sorted({p for p, _ in timings})
    }
    (output / "compute_measurements.json").write_text(
        json.dumps(
            dict(
                setup_seconds=setup_seconds,
                calibration_pass_seconds=calibration_pass_seconds,
                calibration_solve_seconds=solve_seconds,
                calibration_preparation_seconds=calibration_preparation_seconds,
                test_evaluation_seconds=test_evaluation_seconds,
                validation_samples=val_seen,
                calibration_pass_scope="shared full validation forward + data loading + sufficient-statistic reduction for all A2 policies",
                conditional_forward_timings={
                    k: dict(samples=len(v), total_seconds=sum(v), median_seconds=statistics.median(v))
                    for k, v in grouped.items()
                },
                gpu=torch.cuda.get_device_name(),
                torch_version=torch.__version__,
                cuda_runtime=torch.version.cuda,
                amp_dtype="bfloat16" if ns["amp_enabled"] else "float32",
                batch_size=1,
                horizon_steps=40,
                benchmark_scope="warm end-to-end forward on resident inputs; excludes transfer, metrics and cold setup",
            ),
            indent=2,
        )
        + "\n"
    )
    manifest.update(
        status="COMPLETE",
        finished_utc=datetime.now(timezone.utc).isoformat(),
        validation_batches=val_seen,
        test_batches=test_seen,
        mesh_hash=ns["mesh_hash"],
        methods=["AR", "A1", *coefficients, "A3", "A4"],
        lead_sets=leadsets,
        metric_spaces=sorted(frame["space"].unique().tolist()),
        metric_variables=sorted(frame["variable"].unique().tolist()),
        checkpoint_paths={k: str(v) for k, v in ns["checkpoints"].items()},
        matched_apply_at_horizons=sorted(a3.apply_at_horizons),
        checkpoint_sha256={
            k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in ns["checkpoints"].items()
        },
        cohort_index_sha256={
            split: hashlib.sha256((shards / f"index/{split}_tin2_tout40.jsonl").read_bytes()).hexdigest()
            for split in ("val", "test")
        },
        frozen_component_identity="PASS",
        caps_verified="A3 and A4 horizon/channel caps identical",
        original_global_alpha=policies["original_global"],
        matched_global_alpha=policies["matched_global_alpha"],
        code_hashes={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), HERE / "evidence_math.py", ROOT / source["notebook"]]
        },
        cohort_statistics_sha256=hashlib.sha256(
            (output / "per_initialisation.csv.gz").read_bytes()
        ).hexdigest(),
        note="Controls and intervals require separate reporting from the preserved historical comparison.",
    )
    save_manifest()
    print(f"Completed evidence run: {output}", flush=True)


if __name__ == "__main__":
    main()
