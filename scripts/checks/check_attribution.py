"""Run portable Python and unmodified v2 CPU analysis on controlled, short datasets. No weather GPU."""

from pathlib import Path
import contextlib, datetime as dt, sys, tempfile, types, zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from meteomesh.attribution import pipeline as p, weather as w
from meteomesh.attribution import analyse_isra as analysis, validate_isra_exports as v


def test():
    launcher = ROOT / "scripts/eval/run_isra_forecasts.py"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        args = types.SimpleNamespace(skip_null_clim=False)
        p.source_snapshot(out, launcher, "synthetic", args)
        dates = {s: v.read_dates(out / "origins", s) for s in v.SPLITS}
        for region in ["uk", "ukr"]:
            site = w.Site(ROOT, out, region, dates, True)
            for k, path in site.paths.items():
                assert v.digest(path) == (site.ref["graph_sha256"] if k == "graph" else site.ref["hashes"][k])
            assert v.digest(site.stats / site.ref["stats"]) == site.ref["stats_sha256"]
            assert v.digest(site.stats / "A2_matched.npz") == site.ref["alpha_sha256"]
        raw = np.arange(1460 * 3, dtype=float).reshape(1460, 3)
        avg = np.empty_like(raw)
        w.smooth(raw, avg)
        assert np.allclose(avg, np.mean([np.roll(raw, 4 * i, axis=0) for i in range(-15, 16)], axis=0))
        assert np.array_equal(w.at(avg, dt.datetime(2024, 2, 29, 12)), (avg[234] + avg[238]) / 2)
        print("PASS archive, historical inputs, timestamps, leap day and smoothing")
        fake = types.SimpleNamespace(
            inference_mode=contextlib.nullcontext, cuda=types.SimpleNamespace(max_memory_allocated=lambda: 0)
        )
        sys.modules["torch"] = fake
        n = 36
        times, donors = dates["test"]
        times = times[:n]
        donors = list(np.roll(np.arange(n), 7))
        v.NODES["uk"] = 9
        rng = np.random.default_rng(149)
        y = rng.normal(280, 3, (n, 40, 4, 9)).astype("f4")
        a = rng.normal(0, 2, y.shape).astype("f4") + y

        def forecast(s, i):
            x = {m: y[i] + rng.normal(size=y[i].shape).astype("f4") for m in v.files(True)}
            x["clim"].fill(280.0)
            x["obs"] = y[i]
            x["Anchors"][:] = np.nan
            x["Anchors"][v.ANC] = x["ISRA"][v.ANC] = a[i, v.ANC]
            x["NullShuf"][v.ANC] = a[donors[i], v.ANC]
            for m in ["ISRA", "NullShuf", "NullClim"]:
                x[m][:6] = x["AR"][:6]
            for m in ["A2", "A3", "A4"]:
                x[m][:14] = x["AR"][:14]
            return x

        site = types.SimpleNamespace(
            folder=out, dates={s: (times, donors) for s in v.SPLITS}, r="uk", full=True, forecast=forecast
        )
        for s in v.SPLITS:
            p.stream(site, s, True, 5)
            if s == "val":

                def interrupt(s, i):
                    if i == 17:
                        raise KeyboardInterrupt
                    return forecast(s, i)

                site.forecast = interrupt
                try:
                    p.stream(site, s, False, 5)
                except KeyboardInterrupt:
                    pass
                else:
                    raise AssertionError("interrupt not simulated")
                site.forecast = forecast
            done = p.stream(site, s, False, 5)
            assert done["done"] == n and len(done["records"]) == n - 10
            assert p.stream(site, s, False, 5) == done
            for var in v.CHANNELS:
                folder = out / f"{var}_uk" / s
                v.verify(folder, "uk", var, "val", donors, {}, True)
        analysis.check(out, "uk", False)
        v_list = out / "origins/test_origins.csv"
        v_list.write_text("\n".join(v_list.read_text().splitlines()[: n + 1]) + "\n")
        for key in analysis.LEADS:
            q = analysis.analyse(out, "uk", "t2m", key, boot=128)
            assert ("Sparse" in q["ISRA_N"]) == (key != "40")
        p.package(out)
        with zipfile.ZipFile(out / "reports.zip") as z:
            assert z.testzip() is None and not any(f.endswith(".npy") for f in z.namelist())
        assert (out / "results/18/t2m_uk_classes.csv").exists()
        print("PASS synthetic interrupted export, resume, all checks, 18/24/40 attribution, archives")


if __name__ == "__main__":
    test()
