"""G3 evaluation with GPU controls, paired intervals, costs and result ZIP."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

from analysis_outputs import combine_outputs, training_tables

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--region", choices=["uk", "ukr", "both"], default="both")
    p.add_argument("--shards-root", type=Path, help="Shard root when evaluating one region")
    p.add_argument("--uk-shards-root", type=Path)
    p.add_argument("--ukr-shards-root", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument(
        "--preflight", action="store_true", help="Save prerequisites/timing tables; do not run models"
    )
    p.add_argument(
        "--smoke", action="store_true", help="Two validation/test samples by default; no confidence intervals"
    )
    p.add_argument("--max-validation-batches", type=int)
    p.add_argument("--max-test-batches", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--benchmark-repeats", type=int, default=5)
    p.add_argument("--benchmark-warmup", type=int, default=1)
    p.add_argument("--bootstrap-replicates", type=int, default=2000)
    p.add_argument("--block-days", type=int, nargs="+", default=[14, 7, 28])
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse finished regional evaluations after an interrupted pipeline",
    )
    p.add_argument(
        "--analysis-only",
        action="store_true",
        help="Rebuild analysis/ZIP from finished regional outputs without GPU",
    )
    a = p.parse_args()
    if a.shards_root and a.region == "both":
        p.error("Use --uk-shards-root and --ukr-shards-root for both regions")
    if (a.max_validation_batches is not None or a.max_test_batches is not None) and not a.smoke:
        p.error("Batch limits require --smoke")
    if a.analysis_only and (a.preflight or a.smoke or a.resume):
        p.error("--analysis-only cannot be combined with preflight/smoke/resume")
    if a.num_workers is not None and a.num_workers < 0:
        p.error("num-workers must be non-negative")
    if a.benchmark_repeats < 1 or a.benchmark_warmup < 0:
        p.error("Invalid benchmark settings")
    if a.bootstrap_replicates < 100 or any(x < 1 for x in a.block_days):
        p.error("Use at least 100 replicates and positive blocks")
    if not a.smoke and 14 not in a.block_days:
        p.error("Retain the primary 14-day bootstrap block")
    if a.analysis_only and not a.output_dir:
        p.error("--analysis-only requires --output-dir")
    return a


def logged(command, logfile):
    print("Running: " + " ".join(map(str, command)), flush=True)
    with logfile.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            list(map(str, command)),
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if code:
        raise subprocess.CalledProcessError(code, command)


def package_results(output):
    target = output / "control_results.zip"
    files = [
        p
        for p in sorted(output.rglob("*"))
        if p.is_file() and p != target and p.name != "control_results.sha256"
    ]
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            compression = zipfile.ZIP_STORED if path.suffix in [".gz", ".npz"] else zipfile.ZIP_DEFLATED
            archive.write(path, path.relative_to(output).as_posix(), compress_type=compression)
    return target


def main():
    args = arguments()
    start = time.perf_counter()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output_dir or ROOT / "outputs/controls" / ("controls_" + stamp)).resolve()
    if output == ROOT or output in ROOT.parents or output == ROOT / "outputs":
        raise SystemExit("Use a dedicated run directory, e.g. outputs/controls/run01")
    statepath = output / "pipeline_manifest.json"
    previous = json.loads(statepath.read_text()) if statepath.exists() else None
    if previous and not (args.resume or args.analysis_only):
        raise SystemExit("Output exists; choose a new directory, --resume or --analysis-only")
    if args.analysis_only and not previous:
        raise SystemExit("No pipeline manifest in the supplied output directory")
    output.mkdir(parents=True, exist_ok=True)
    analysis = output / "analysis"
    analysis.mkdir(exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    regions = (
        previous["regions"]
        if args.analysis_only
        else (["uk", "ukr"] if args.region == "both" else [args.region])
    )
    spec = json.loads((ROOT / "configs/analysis/comparison_protocol.json").read_text())
    roots = {}
    for region in regions:
        supplied = getattr(args, region + "_shards_root") or args.shards_root
        if supplied is None and args.resume and previous:
            supplied = previous["shard_roots"][region]
        roots[region] = (
            str(Path(supplied).resolve())
            if supplied
            else str(ROOT / ("data/shards_g1_g2" + ("_ukr" if region == "ukr" else "")))
        )
    settings = dict(
        smoke=args.smoke,
        max_validation_batches=args.max_validation_batches,
        max_test_batches=args.max_test_batches,
        num_workers=args.num_workers,
        benchmark_repeats=args.benchmark_repeats,
        benchmark_warmup=args.benchmark_warmup,
    )
    if args.resume and previous:
        if (
            previous["regions"] != regions
            or previous["evaluation_settings"] != settings
            or previous["shard_roots"] != roots
        ):
            raise SystemExit(
                "Resume settings differ from the saved evaluation; use the original settings or a new directory"
            )
        for name in ["run_evidence_evaluation.py", "evidence_math.py"]:
            old = output / "code" / name
            if old.exists() and old.read_bytes() != (HERE / name).read_bytes():
                raise SystemExit(
                    "Evaluation code changed since this pipeline started; use a new output directory"
                )
    state = (
        dict(previous)
        if previous
        else dict(
            regions=regions,
            shard_roots=roots,
            evaluation_settings=settings,
            started_utc=datetime.now(timezone.utc).isoformat(),
        )
    )
    state.update(status="RUNNING", protocol="G3 controlled rollout")

    def save():
        statepath.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    save()
    training_tables(analysis)
    snapshot = output / ("analysis_code" if args.analysis_only else "code")
    snapshot.mkdir(exist_ok=True)
    for name in [
        "run_controls.py",
        "run_evidence_evaluation.py",
        "bootstrap_differences.py",
        "evidence_math.py",
        "analysis_outputs.py",
    ]:
        shutil.copy2(HERE / name, snapshot / name)
    shutil.copy2(
        ROOT / "configs/analysis/training_times_reported.json", snapshot / "training_times_reported.json"
    )
    shutil.copy2(ROOT / "configs/analysis/comparison_protocol.json", snapshot / "comparison_protocol.json")
    state["analysis_code_sha256" if args.analysis_only else "code_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir() if p.is_file()
    }
    try:
        if not args.analysis_only:
            preflights = {}
            for region in regions:
                command = [
                    sys.executable,
                    str(HERE / "run_evidence_evaluation.py"),
                    "--region",
                    region,
                    "--shards-root",
                    roots[region],
                    "--preflight",
                ]
                result = subprocess.run(
                    command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
                )
                (logs / (region + "_preflight.log")).write_text(
                    result.stdout + result.stderr, encoding="utf-8"
                )
                if result.returncode:
                    raise RuntimeError(f"{region} preflight failed; inspect its log")
                preflights[region] = json.loads(result.stdout)
            (output / "preflight.json").write_text(json.dumps(preflights, indent=2) + "\n")
            ready = all(p["ready"] for p in preflights.values())
            if args.preflight:
                state.update(
                    status="PREFLIGHT_READY" if ready else "PREREQUISITES_MISSING", preflight=preflights
                )
                save()
                print(json.dumps(dict(status=state["status"], output=str(output)), indent=2))
                return
            if not ready:
                raise RuntimeError(
                    "Prerequisites missing; inspect preflight.json. No model evaluation was started."
                )
            for region in regions:
                run = output / region
                record = run / "run_manifest.json"
                completed = record.exists() and json.loads(record.read_text()).get("status") == "COMPLETE"
                if completed and args.resume:
                    print(f"Reusing completed {region} evaluation", flush=True)
                else:
                    if record.exists():
                        raise RuntimeError(
                            f"{region} is incomplete. Keep its outputs and restart in a new output directory; --resume reuses finished regional evaluations only."
                        )
                    command = [
                        sys.executable,
                        str(HERE / "run_evidence_evaluation.py"),
                        "--region",
                        region,
                        "--shards-root",
                        roots[region],
                        "--output-dir",
                        str(run),
                        "--benchmark-repeats",
                        str(args.benchmark_repeats),
                        "--benchmark-warmup",
                        str(args.benchmark_warmup),
                    ]
                    if args.num_workers is not None:
                        command += ["--num-workers", str(args.num_workers)]
                    if args.smoke:
                        command += ["--smoke"]
                    for name in ["max_validation_batches", "max_test_batches"]:
                        value = getattr(args, name)
                        if value is not None:
                            command += ["--" + name.replace("_", "-"), str(value)]
                    state["current_stage"] = region + "_evaluation"
                    save()
                    logged(command, logs / (region + "_evaluation.log"))
        # Analysis-only is also usable after a GPU job is copied to a CPU machine.
        for region in regions:
            run = output / region
            record = json.loads((run / "run_manifest.json").read_text())
            if record["status"] != "COMPLETE":
                raise RuntimeError(f"{region} numerical evaluation is incomplete")
            if record["test_scope"] == "full_test":
                state["current_stage"] = region + "_bootstrap"
                save()
                command = [
                    sys.executable,
                    str(HERE / "bootstrap_differences.py"),
                    "--run-dir",
                    str(run),
                    "--replicates",
                    str(args.bootstrap_replicates),
                    "--seed",
                    str(args.seed),
                    "--block-days",
                    *map(str, args.block_days),
                ]
                logged(command, logs / (region + "_bootstrap.log"))
            else:
                print(
                    f"{region}: smoke results; temporal confidence intervals intentionally skipped",
                    flush=True,
                )
        state["current_stage"] = "analysis"
        save()
        inventory = combine_outputs([output / r for r in regions], analysis, spec)
        partial = any(
            (output / r / "bootstrap_manifest.json").exists()
            and json.loads((output / r / "bootstrap_manifest.json").read_text())["status"] != "COMPLETE"
            for r in regions
        )
        smoke = any(
            json.loads((output / r / "run_manifest.json").read_text())["test_scope"] != "full_test"
            for r in regions
        )
        state.update(
            status="SMOKE_COMPLETE" if smoke else "COMPLETE_WITH_INTERVAL_GAPS" if partial else "COMPLETE",
            finished_utc=datetime.now(timezone.utc).isoformat(),
            wall_seconds_this_invocation=time.perf_counter() - start,
            bootstrap_settings=dict(
                replicates=args.bootstrap_replicates,
                block_days=args.block_days,
                seed=args.seed,
                season_stratification="quarter",
            ),
            analysis_rows=inventory,
            current_stage="finished",
            result_archive="control_results.zip",
        )
        save()
        archive = package_results(output)
        (output / "control_results.sha256").write_text(
            hashlib.sha256(archive.read_bytes()).hexdigest() + "  " + archive.name + "\n"
        )
        print(
            json.dumps(
                dict(
                    status=state["status"],
                    analysis=str(analysis),
                    result_archive=str(archive),
                    rows=inventory,
                ),
                indent=2,
            )
        )
    except BaseException as error:
        state.update(
            status="INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
            error=str(error),
            failed_utc=datetime.now(timezone.utc).isoformat(),
        )
        save()
        raise


if __name__ == "__main__":
    main()
