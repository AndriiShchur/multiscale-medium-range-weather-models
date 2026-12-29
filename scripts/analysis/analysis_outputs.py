"""Create flat analysis tables from measured evidence runs and reported training times."""

from __future__ import annotations
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def training_tables(folder):
    source = json.loads(
        (HERE.parents[1] / "configs/analysis/training_times_reported.json").read_text(encoding="utf-8")
    )
    rows = []
    for record in source["records"]:
        row = {
            k: record[k]
            for k in ["experiment", "stage", "model", "epochs", "epoch_seconds", "reported_total_seconds"]
        }
        row["total_provenance"] = record.get("total_provenance", "author-reported total")
        product = row["epochs"] * row["epoch_seconds"]
        row.update(
            epochs_times_rounded_epoch_seconds=product,
            total_rounding_difference_seconds=row["reported_total_seconds"] - product,
            epoch_hours=row["epoch_seconds"] / 3600,
            reported_total_hours=row["reported_total_seconds"] / 3600,
            source=source["source"],
            provenance=source["provenance"],
            hardware=source["hardware"],
            epoch_time_scope=source["epoch_time_scope"],
        )
        rows.append(row)
    write_csv(folder / "training_times.csv", rows)
    by_key = {(r["experiment"], r["stage"]): r for r in rows}
    methods = [
        "AR",
        "A1",
        "alpha1_all",
        "alpha1_gate_support",
        "maxblend_matched",
        "A2-global-original",
        "A2-granular-original",
        "A2-global-matched",
        "A2-granular-matched",
        "A3",
        "A4",
    ]
    pipelines = []
    for experiment in ["UK", "UKR"]:
        base = sum(by_key[(experiment, s)]["reported_total_seconds"] for s in ["D4", "AR"])
        anchor = by_key[(experiment, "A1")]["reported_total_seconds"]
        for method in methods:
            shared_anchor = 0 if method == "AR" else anchor
            gate = by_key[(experiment, method)]["reported_total_seconds"] if method in ["A3", "A4"] else 0
            pipelines.append(
                dict(
                    experiment=experiment,
                    method=method,
                    shared_AR_training_seconds=base,
                    shared_A1_training_seconds=shared_anchor,
                    additional_gate_training_seconds=gate,
                    total_reported_training_seconds=base + shared_anchor + gate,
                    total_reported_training_hours=(base + shared_anchor + gate) / 3600,
                    provenance="user_reported",
                    calibration_included=False,
                    note="Shared stages are counted once per pipeline. A4 does not include A3 training. Calibration is measured separately.",
                )
            )
    write_csv(folder / "training_pipeline_costs.csv", pipelines)
    (folder / "training_time_provenance.json").write_text(
        json.dumps(source, indent=2) + "\n", encoding="utf-8"
    )
    return rows


def summarize_region(run_dir, spec):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    if manifest["status"] != "COMPLETE":
        raise ValueError(f"Incomplete numerical run: {run_dir}")
    experiment = manifest["experiment"]
    source = read_csv(run_dir / "evidence_all_models_metrics.csv")
    grouped = defaultdict(dict)
    shared_counts = defaultdict(set)
    for row in source:
        group = (row["space"], row["variable"], row["model"])
        step = int(row["step"])
        if step in grouped[group]:
            raise ValueError(f"Duplicate metric key: {group}/{step}")
        if int(row["lead_hours"]) != step * 6:
            raise ValueError("Incorrect lead-hour coordinate")
        if row["test_scope"] != manifest["test_scope"]:
            raise ValueError("Metric scope differs from run manifest")
        if not all(math.isfinite(float(row[m])) and float(row[m]) >= 0 for m in ["MAE", "RMSE"]):
            raise ValueError("Non-finite/negative metric")
        if int(row["N"]) <= 0:
            raise ValueError("Non-positive verification count")
        grouped[group][step] = row
        shared_counts[(row["space"], row["variable"], step)].add(int(row["N"]))
    if any(len(counts) != 1 for counts in shared_counts.values()):
        raise ValueError("Method verification counts differ")
    spaces = manifest.get("metric_spaces", spec["spaces"])
    variables = manifest.get("metric_variables", spec["supplementary_variables"])
    for space in spaces:
        for variable in variables:
            for method in manifest["methods"]:
                expected = set(spec["lead_sets"]["anchor_windows"] if method == "A1" else range(1, 41))
                if set(grouped[(space, variable, method)]) != expected:
                    raise ValueError(f"Missing metric coverage: {space}/{variable}/{method}")
    leads = dict(spec["lead_sets"])
    leads.update(manifest["lead_sets"])
    aggregate = []
    lookup = {}
    for (space, variable, method), values in sorted(grouped.items()):
        for lead_set, steps in leads.items():
            if not set(steps) <= set(values):
                continue
            selected = [values[s] for s in steps]
            n = sum(int(r["N"]) for r in selected)
            mae = math.fsum(float(r["MAE"]) * int(r["N"]) for r in selected) / n
            rmse = math.sqrt(math.fsum(float(r["RMSE"]) ** 2 * int(r["N"]) for r in selected) / n)
            row = dict(
                experiment=experiment,
                space=space,
                variable=variable,
                lead_set=lead_set,
                method=method,
                steps=len(steps),
                verification_contributions=n,
                MAE=mae,
                RMSE=rmse,
                test_scope=manifest["test_scope"],
            )
            aggregate.append(row)
            lookup[(space, variable, lead_set, method)] = row
    for row in aggregate:
        ar = lookup[(row["space"], row["variable"], row["lead_set"], "AR")]
        for metric in ["MAE", "RMSE"]:
            row[f"{metric}_skill_vs_AR_pct"] = 100 * (1 - row[metric] / ar[metric]) if ar[metric] else None
    comparisons = []
    for row in aggregate:
        for method, reference in manifest["bootstrap_comparisons"]:
            if row["method"] != method:
                continue
            ref = lookup.get((row["space"], row["variable"], row["lead_set"], reference))
            if ref is None:
                continue
            comparison = {k: row[k] for k in ["experiment", "space", "variable", "lead_set", "method"]}
            comparison.update(reference=reference, steps=row["steps"], test_scope=manifest["test_scope"])
            for metric in ["MAE", "RMSE"]:
                comparison.update(
                    {
                        f"{metric}_method": row[metric],
                        f"{metric}_reference": ref[metric],
                        f"{metric}_difference_method_minus_reference": row[metric] - ref[metric],
                        f"{metric}_skill_vs_reference_pct": (
                            100 * (1 - row[metric] / ref[metric]) if ref[metric] else None
                        ),
                    }
                )
            comparisons.append(comparison)
    benchmark = [dict(experiment=experiment, **row) for row in read_csv(run_dir / "inference_benchmark.csv")]
    compute = json.loads((run_dir / "compute_measurements.json").read_text())
    timing = dict(
        experiment=experiment,
        test_scope=manifest["test_scope"],
        validation_batches=manifest["validation_batches"],
        test_batches=manifest["test_batches"],
    )
    for field in [
        "setup_seconds",
        "calibration_pass_seconds",
        "calibration_solve_seconds",
        "calibration_preparation_seconds",
        "test_evaluation_seconds",
        "gpu",
        "torch_version",
        "cuda_runtime",
        "amp_dtype",
        "batch_size",
        "horizon_steps",
    ]:
        timing[field] = compute.get(field)
    timing.update(
        calibration_scope=manifest["calibration_scope"],
        pass_shared_by_all_A2_policies=True,
        calibration_scope_note="Pass includes data loading and model inference; solver time is separate. Timings use the current evaluation hardware.",
    )
    intervals = (
        read_csv(run_dir / "paired_block_intervals.csv")
        if (run_dir / "paired_block_intervals.csv").exists()
        else []
    )
    for interval in intervals:
        group = (interval["space"], interval["variable"], interval["lead_set"])
        metric = interval["metric"]
        for column, method in [
            ("error_method", interval["method"]),
            ("error_reference", interval["reference"]),
        ]:
            if column not in interval:
                continue
            expected = lookup[(*group, method)][metric]
            if not math.isclose(float(interval[column]), expected, rel_tol=5e-6, abs_tol=1e-10):
                raise ValueError(
                    f"Per-origin uncertainty estimate disagrees with pooled metric: {group}/{method}/{metric}"
                )
    return dict(
        aggregate=aggregate, comparisons=comparisons, benchmark=benchmark, timing=timing, intervals=intervals
    )


def combine_outputs(region_dirs, folder, spec):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    training_tables(folder)
    all_rows = defaultdict(list)
    for directory in region_dirs:
        data = summarize_region(directory, spec)
        for kind in ["aggregate", "comparisons", "benchmark", "intervals"]:
            all_rows[kind].extend(data[kind])
        all_rows["timing"].append(data["timing"])
    write_csv(folder / "pooled_metrics.csv", all_rows["aggregate"])
    write_csv(folder / "method_comparisons.csv", all_rows["comparisons"])
    write_csv(
        folder / "primary_graph_subroi.csv",
        [
            r
            for r in all_rows["aggregate"]
            if r["space"] == spec["primary_space"]
            and r["variable"] in spec["main_variables"]
            and r["lead_set"] in ["full_rollout", "anchor_windows", "matched_propagated_non_anchor_steps"]
        ],
    )
    write_csv(folder / "inference_benchmark.csv", all_rows["benchmark"])
    write_csv(folder / "calibration_compute.csv", all_rows["timing"])
    write_csv(folder / "paired_block_intervals.csv", all_rows["intervals"])
    if not all_rows["intervals"] and (folder / "paired_block_intervals.csv").exists():
        (folder / "paired_block_intervals.csv").unlink()
    uncertainty = {}
    for directory in map(Path, region_dirs):
        region = json.loads((directory / "run_manifest.json").read_text())["experiment"]
        metadata = directory / "bootstrap_manifest.json"
        uncertainty[region] = (
            json.loads(metadata.read_text())["status"] if metadata.exists() else "NOT_RUN_SMOKE_OR_MISSING"
        )
    inventory = {name: len(rows) for name, rows in all_rows.items()}
    (folder / "analysis_manifest.json").write_text(
        json.dumps(
            dict(
                status=(
                    "SMOKE"
                    if any(r["test_scope"] != "full_test" for r in all_rows["aggregate"])
                    else "COMPLETE"
                ),
                rows=inventory,
                skill_convention="Positive percent means lower error; differences are method minus reference.",
                uncertainty_status_by_region=uncertainty,
                uncertainty_scope="Intervals cover main variables on graph Sub-ROI only, conditional on selected weights and fitted alpha.",
                training_times="Author-reported historical wall times; do not equate their hardware with the measured evaluation GPU.",
            ),
            indent=2,
        )
        + "\n"
    )
    (folder / "README.md").write_text(
        """# Analysis outputs

`primary_graph_subroi.csv`: main variables on the full horizon, anchor windows and the 18 matched post-correction non-anchor positions.

`pooled_metrics.csv`: all 22 channels plus physical precipitation, all four spaces and all eligible protocol lead sets. RMSE is pooled from squared errors, not averaged over lead RMSE values.

`method_comparisons.csv`: matched error differences and percentage skill with explicitly named references.

`paired_block_intervals.csv`: pointwise paired temporal-block intervals for graph Sub-ROI main variables. Absent for smoke runs or when no time segment supports the requested blocks. Block-length/short-segment status is in each regional bootstrap manifest.

`inference_benchmark.csv`: warm independent forward timings and CUDA peak allocations. A1 has ten positions, not a full trajectory. Total allocations include all resident models; incremental allocations are also reported.

`calibration_compute.csv`: complete shared validation/calibration pass, joint coefficient solve, preparation and test-stage times on the recorded GPU. The shared pass is not charged separately to every A2 variant.

`training_times.csv` and `training_pipeline_costs.csv`: supplied historical training durations, with shared stages counted once. The two 2-second rounding differences are retained. UKR D4 uses the corrected 14-checkpoint-epoch count and a duration derived from the supplied per-epoch time.

All scientific interpretations must retain per-region, per-variable and matched-support distinctions. Smoke/subset results are not full-test evidence. Physical precipitation here is the preceding hourly accumulation in metres. The attribution export converts it to millimetres.
""",
        encoding="utf-8",
    )
    return inventory
