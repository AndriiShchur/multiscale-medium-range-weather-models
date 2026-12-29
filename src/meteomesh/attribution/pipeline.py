"""One-command weather export, checks, resuming and attribution."""

from __future__ import annotations
import argparse, contextlib, gc, os, platform, shutil, sys, time, traceback, zipfile
from .validate_isra_exports import (
    BASE,
    ROOT,
    REFERENCE,
    NODES,
    CHANNELS,
    ANC,
    SPLITS,
    digest,
    files,
    read_dates,
    need,
    log,
    save,
    verify,
    np,
    json,
    Path,
    datetime,
    timezone,
)
from .weather import Site
from .analyse_isra import analyse, check, LEADS


class Tee:
    def __init__(self, stream, f):
        self.stream, self.file = stream, f

    def write(self, s):
        self.file.write(s)
        self.file.flush()
        return self.stream.write(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def isatty(self):
        return False


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT, help="Workspace containing data and lightning_logs")
    p.add_argument("--out", type=Path, help="Default ROOT/outputs/isra. Reuse to resume.")
    p.add_argument("--region", choices=["both", "uk", "ukr"], default="both")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Verify all inputs, timestamps and models")
    mode.add_argument(
        "--pilot-only", action="store_true", help="Climatology and 10 val + 10 test origins per region"
    )
    mode.add_argument(
        "--analyse-only", action="store_true", help="Recheck completed arrays and run CPU analysis only"
    )
    p.add_argument(
        "--skip-null-clim", action="store_true", help="Omit optional full-state climatological control"
    )
    p.add_argument(
        "--with-lorenz", action="store_true", help="Also execute the separate FULL Lorenz-96 notebook on CPU"
    )
    p.add_argument(
        "--every", type=int, default=10, help="Save progress and print ETA every N forecast origins"
    )
    a = p.parse_args()
    if a.every < 1:
        p.error("positive --every required")
    a.root = a.root.resolve()
    a.out = (a.out or a.root / "outputs/isra").resolve()
    if a.out in (a.root, ROOT, a.root / "outputs", ROOT / "outputs") or a.out in ROOT.parents:
        p.error("Choose a dedicated output folder")
    if a.out.is_dir() and not (a.out / "protocol.json").exists() and any(a.out.iterdir()):
        p.error("Choose an empty directory or an existing ISRA export")
    a.regions = ["uk", "ukr"] if a.region == "both" else [a.region]
    return a


def disk(a):
    if a.analyse_only:
        return
    # Count only missing allocations on a resumed run. Includes pilot and a temporary rolling sum.
    required = 0

    def missing(path, n):
        if not path.exists():
            return n
        st = path.stat()
        return max(0, n - getattr(st, "st_blocks", st.st_size // 512) * 512)

    extra = 0
    for r in a.regions:
        n = NODES[r]
        d = a.out / "climatology" / r
        if not (d / "complete.json").is_file():
            required += 1460 * 4 * 4 * n
            if not a.skip_null_clim:
                size = 1460 * 22 * 4 * (52706 if r == "uk" else 51438)
                required += size
                extra = max(extra, size)
        for var in CHANNELS:
            for top in [a.out / "pilot"] if a.pilot_only else [a.out / "pilot", a.out]:
                for s in SPLITS:
                    count = 10 if top != a.out else (500 if s == "val" else 1412)
                    for name in files(not a.skip_null_clim):
                        required += missing(top / f"{var}_{r}" / s / f"{name}.npy", count * 40 * n * 4)
    free = shutil.disk_usage(a.out).free
    reserve = 5_000_000_000
    log(
        f"Disk free {free/1e9:.2f} GB. Estimated additional outputs {required/1e9:.2f} GB, "
        f"temporary {extra/1e9:.2f} GB, reserve 5 GB"
    )
    need(
        free >= required + extra + reserve,
        "Insufficient disk. Free space or start a separate run with --skip-null-clim.",
    )


def sync(arrays):
    for block in arrays.values():
        for x in block.values():
            x.flush()


def stream(site, split, pilot, every):
    import torch

    r = site.r
    base = site.folder / "pilot" if pilot else site.folder
    n = 10 if pilot else len(site.dates[split][0])
    marker = base / "state" / f"{r}_{split}.json"
    state = json.loads(marker.read_text()) if marker.exists() else {"done": 0, "seconds": 0.0, "records": []}
    pos = state["done"]
    need(0 <= pos <= n, "Invalid resume position")
    arrays = {}
    for v in CHANNELS:
        folder = base / f"{v}_{r}" / split
        folder.mkdir(parents=True, exist_ok=True)
        shape = (n, 40, NODES[r])
        arrays[v] = {}
        for m in files(site.full):
            path = folder / (m + ".npy")
            if pos:
                x = np.load(path, mmap_mode="r+")
                need(x.shape == shape and x.dtype == np.float32, f"Invalid resume array {path}")
            else:
                x = np.lib.format.open_memmap(path, "w+", dtype=np.float32, shape=shape)
                if not pilot:
                    x[:10] = np.load(site.folder / "pilot" / f"{v}_{r}" / split / (m + ".npy"), mmap_mode="r")
            arrays[v][m] = x
    if not pilot:
        pos = max(10, pos)
    label = f'{r.upper()} {"pilot" if pilot else "full"} {split}'
    log(label, "starting at", pos, "of", n)
    before = time.monotonic()
    with torch.inference_mode():
        for i in range(pos, n):
            begin = time.monotonic()
            values = site.forecast(split, i)
            for m, x in values.items():
                need(x.shape == (40, 4, NODES[r]), f"Unexpected output shape {m} {x.shape}")
                need(
                    np.isfinite(x[ANC] if m == "Anchors" else x).all(), f"Invalid values {label} row={i} {m}"
                )
                for j, v in enumerate(CHANNELS):
                    arrays[v][m][i] = x[:, j]
            state["records"].append([i, site.dates[split][0][i].isoformat(), time.monotonic() - begin])
            if (i + 1) % every == 0 or i == n - 1 or i == pos:
                sync(arrays)
                now = time.monotonic()
                state["seconds"] += now - before
                before = now
                state["done"] = i + 1
                state["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
                save(marker, state)
                avg = state["seconds"] / len(state["records"])
                log(
                    label,
                    f"{i+1}/{n} ({100*(i+1)/n:.1f}%) {avg:.2f}s/origin ETA {avg*(n-i-1)/60:.1f} min | "
                    f"free {shutil.disk_usage(base).free/1e9:.1f} GB",
                )
                need(
                    shutil.disk_usage(base).free > 2_000_000_000,
                    "Low disk, checkpoint saved. Free space and rerun.",
                )
    if pilot:
        times = site.dates[split][0][:10]
        for v in CHANNELS:
            (base / f"{v}_{r}" / split / "origins.csv").write_text(
                "index,origin\n"
                + "".join(f'{i},{t.isoformat(timespec="minutes")}\n' for i, t in enumerate(times))
            )
    return state


def verify_region(a, r, dates, pilot):
    top = a.out / "pilot" if pilot else a.out
    ref = json.loads(REFERENCE.read_text())[r]
    for s in SPLITS:
        marker = top / "state" / f"{r}_{s}.json"
        need(
            marker.is_file()
            and json.loads(marker.read_text())["done"] == (10 if pilot else len(dates[s][0])),
            f"{r} {s}: incomplete export",
        )
        for var in CHANNELS:
            verify(top / f"{var}_{r}" / s, r, var, s, dates[s][1], ref["rmse"], not a.skip_null_clim, pilot)
    check(a.out, r, pilot)


def package(out):
    # Do not duplicate the large raw tensors. Include audit records, code and the small result tables.
    tmp = out / "reports.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for f in sorted(out.rglob("*")):
            if not f.is_file() or f == tmp or f.name in ("reports.zip", ".lock") or f.suffix == ".npy":
                continue
            if f.suffix == ".tmp":
                continue
            z.write(f, f.relative_to(out).as_posix())
    os.replace(tmp, out / "reports.zip")
    log("Reports archive (arrays separate):", out / "reports.zip")


def source_snapshot(out, launcher, identity, a):
    f = out / "protocol.json"
    spec = {
        "bundle": identity,
        "null_clim": not a.skip_null_clim,
        "cohorts": {"val": 500, "test": 1412},
        "variables": {"t2m": "K", "u10": "m/s", "v10": "m/s", "tp": "mm per preceding hour"},
        "method": "ISRA=alpha1_all, A2=historical granular matched, A3/A4=frozen learned gates",
        "shuffled": "one full-state donor for all windows from supplied CSV",
        "primary": "18 non-anchor steps, dependent multiplier (Bartlett, 14 calendar days)",
        "additional": "24 non-anchor steps and all 40 (no Sparse on 40)",
    }
    if f.exists():
        need(
            json.loads(f.read_text()) == spec, "Different code or NullClim option. Use a new --out directory."
        )
    else:
        need(not any(out.rglob("*.npy")), "Untracked arrays found. Use a fresh --out.")
        save(f, spec)
    from .make_origins import write_origins
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        origins = Path(tmp) / "origins"
        write_origins(origins)
        for src in origins.glob("*.csv"):
            dest = out / "origins" / src.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                need(src.read_bytes() == dest.read_bytes(), f"Changed donor list {dest}")
            else:
                shutil.copyfile(src, dest)
    for src in inputs(launcher):
        dest = out / "code" / src.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)


LORENZ = ROOT / "notebooks/experiments/ISRA_Lorenz96_Experiment_v5.ipynb"


def inputs(launcher):
    yield from sorted(BASE.glob("*.py"))
    yield from (REFERENCE, ROOT / "requirements.txt", launcher)
    for region, ref in json.loads(REFERENCE.read_text()).items():
        yield from (ROOT / name for name in ref["configs"].values())
        yield ROOT / "data/stats" / region / ref["stats"]
        yield ROOT / "data/stats" / region / "A2_matched.npz"


def cli(launcher):
    import hashlib

    fingerprint = hashlib.sha256()
    for src in inputs(launcher):
        fingerprint.update(src.relative_to(ROOT).as_posix().encode())
        fingerprint.update(digest(src).encode())
    main(launcher, fingerprint.hexdigest())


def lorenz(out):
    import nbformat
    from nbclient import NotebookClient

    d = out / "lorenz"
    d.mkdir(exist_ok=True)
    if (d / "complete.json").exists():
        return
    log("Lorenz-96 FULL on CPU")
    nb = nbformat.read(LORENZ, as_version=4)
    nb.cells.insert(0, nbformat.v4.new_code_cell(f"import os\nos.environ['ISRA_LORENZ_DIR'] = {str(d)!r}"))
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(d)}})

    def progress(cell, cell_index, **kw):
        log("Lorenz-96", cell_index + 1, "/", len(nb.cells))

    client.on_cell_start = progress
    try:
        client.execute()
    finally:
        nbformat.write(nb, d / "executed.ipynb")
    save(d / "complete.json", {"status": "executed"})


def env_check(a):
    import importlib.util

    modules = ["torch", "torch_scatter", "pytorch_lightning", "yaml", "torchmetrics"]
    if a.with_lorenz:
        modules += ["nbformat", "nbclient", "ipykernel", "matplotlib"]
        need(shutil.which(os.getenv("CC", "gcc")) or shutil.which("clang"), "Install gcc/clang for Lorenz")
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    need(not missing, f"Missing Python modules: {missing}")
    import torch, torch_scatter, pytorch_lightning, yaml

    need(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Need a CUDA GPU with bfloat16")
    env = dict(
        python=sys.version,
        os=platform.platform(),
        gpu=torch.cuda.get_device_name(),
        vram=torch.cuda.get_device_properties(0).total_memory,
        torch=torch.__version__,
        numpy=np.__version__,
        cuda=torch.version.cuda,
        torch_scatter=torch_scatter.__version__,
        lightning=pytorch_lightning.__version__,
        argv=sys.argv,
    )
    log("Environment", env)
    save(a.out / "metadata" / time.strftime("environment_%Y%m%dT%H%M%SZ.json", time.gmtime()), env)
    return torch


def process(a, launcher, identity):
    log("START", a.regions, "output", a.out)
    source_snapshot(a.out, launcher, identity, a)
    dates = {s: read_dates(a.out / "origins", s) for s in SPLITS}
    disk(a)
    if not a.analyse_only:
        sites = [Site(a.root, a.out, r, dates, not a.skip_null_clim) for r in a.regions]
        issues = []
        for site in sites:
            try:
                site.check_paths()
            except Exception as ex:
                issues.append(str(ex))
        need(not issues, "\n".join(issues))
        torch = env_check(a)
        # Complete preflight of BOTH regions before the first expensive computation.
        for site in sites:
            site.inspect()
            site.models()
            with torch.inference_mode():
                log(site.r, "smoke test on real G3 input before climatology")
                states = site.window("val", dates["val"][0][0], 2)
                anchors, first = site.first((states, *site.static))
                need(
                    tuple(anchors.shape) == (1, 5, 2, 22, site.n)
                    and tuple(first.shape) == (1, 8, 22, site.n),
                    "Invalid G3 prediction layout",
                )
                need(
                    np.isfinite(site.physical(first)).all()
                    and np.isfinite(site.physical(anchors.flatten(1, 2))).all(),
                    "Non-finite smoke predictions",
                )
                del states, anchors, first
            site.cache.clear()
            save(site.meta / "preflight.json", dict(inputs=site.paths, shards=site.shards, status="ok"))
        if a.check_only:
            return
        for pilot in [True, False]:
            for site in sites:
                if pilot:
                    site.climate()
                for s in SPLITS:
                    stream(site, s, pilot, a.every)
                site.cache.clear()
                verify_region(a, site.r, dates, pilot)
                package(a.out)
            if a.pilot_only:
                return
        del site, sites
        gc.collect()
        torch.cuda.empty_cache()
    else:
        for r in a.regions:
            verify_region(a, r, dates, False)
    for var in CHANNELS:
        for r in a.regions:
            for key in LEADS:
                log("ANALYSIS", var, r, key, "leads")
                analyse(a.out, r, var, key)
        package(a.out)
    if a.with_lorenz:
        lorenz(a.out)
    for r in a.regions:
        log("Recording SHA256 for all outputs", r)
        hashes = {}
        for folder in [a.out / f"{v}_{r}" for v in CHANNELS] + [a.out / "climatology" / r]:
            for f in sorted(folder.rglob("*.npy")):
                hashes[f.relative_to(a.out).as_posix()] = digest(f)
        save(a.out / "metadata" / r / "array_sha256.json", hashes)


def main(launcher, identity):
    a = arguments()
    a.out.mkdir(parents=True, exist_ok=True)
    lock = (a.out / ".lock").open("a")
    if os.name == "posix":
        import fcntl

        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another run is using this output directory")
    with (
        (a.out / "run.log").open("a", encoding="utf8", buffering=1) as file,
        contextlib.redirect_stdout(Tee(sys.stdout, file)),
        contextlib.redirect_stderr(Tee(sys.stderr, file)),
    ):
        status = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "regions": a.regions,
            "state": "RUNNING",
            "command": sys.argv,
        }
        save(a.out / "status.json", status)
        try:
            process(a, launcher, identity)
            status["state"] = "CHECKED" if a.check_only else "PILOT_COMPLETE" if a.pilot_only else "COMPLETE"
        except BaseException as err:
            status.update(
                state="INTERRUPTED" if isinstance(err, KeyboardInterrupt) else "FAILED", error=str(err)
            )
            traceback.print_exc()
            raise
        finally:
            status["ended_utc"] = datetime.now(timezone.utc).isoformat()
            log(status["state"], a.regions)
            save(a.out / "status.json", status)
            if status["state"] in ("PILOT_COMPLETE", "COMPLETE"):
                package(a.out)
