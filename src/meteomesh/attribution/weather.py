"""Historical G3 kernels, mmap-backed shards and train-only calendar climatology."""

from collections import OrderedDict
import calendar, time
from types import SimpleNamespace
from .validate_isra_exports import (
    ROOT,
    REFERENCE,
    NODES,
    ANC,
    TOL,
    SPLITS,
    CHANNELS,
    files,
    need,
    log,
    save,
    digest,
    datetime,
    timedelta,
    timezone,
    np,
    json,
    Path,
)


def slot(t):
    # A 365-day year. Feb 29 is handled separately.
    return (t.replace(year=2001).timetuple().tm_yday - 1) * 4 + t.hour // 6


def at(climate, t):
    if (t.month, t.day) == (2, 29):
        return 0.5 * (climate[slot(t - timedelta(days=1))] + climate[slot(t + timedelta(days=1))])
    return climate[slot(t)]


def smooth(raw, out):
    """Cyclic 31-day mean, keeping the four slots separate. Bounded RAM even for full graphs."""
    x = raw.reshape(365, 4, *raw.shape[1:])
    y = out.reshape(x.shape)
    acc = np.zeros_like(x[0], dtype=np.float64)
    for k in range(-15, 16):
        acc += x[k % 365]
    for k in range(365):
        np.divide(acc, 31, out=y[k])
        acc -= x[(k - 15) % 365]
        acc += x[(k + 16) % 365]


def get_paths(root, r, ref):
    paths = {k: root / v for k, v in ref["paths"].items()}
    graph = root / "data/graph"
    choices = [graph / r / ref["graph"], graph / r.upper() / ref["graph"], graph / ref["graph"]]
    paths["graph"] = next((x for x in choices if x.is_file()), choices[0])
    return paths


def all_months():
    for year in range(1980, 2025):
        split = "train" if year < 2014 else "val" if year < 2024 else "test"
        for month in range(1, 13):
            yield split, f"{year}-{month:02}"


class Site:
    def __init__(self, root, folder, r, dates, full):
        self.r, self.folder, self.dates, self.full = r, folder, dates, full
        self.ref = json.loads(REFERENCE.read_text())[r]
        self.paths = get_paths(root, r, self.ref)
        self.shards = root / "data" / ("shards_g1_g2" if r == "uk" else "shards_g1_g2_ukr")
        if (
            r == "uk"
            and not (self.shards / "train").is_dir()
            and (root / "data/shards_g1_g2_uk/train").is_dir()
        ):
            self.shards = root / "data/shards_g1_g2_uk"
        self.stats = ROOT / "data/stats" / r
        self.cache = OrderedDict()
        self.index = {}
        self.meta = folder / "metadata" / r
        self.meta.mkdir(parents=True, exist_ok=True)

    def shard(self, s, m):
        return self.shards / s / ("graph_" + m + ".pt")

    def check_paths(self):
        missing = [
            str(p)
            for p in [*self.paths.values(), *(self.shard(s, m) for s, m in all_months())]
            if not p.is_file() or p.stat().st_size == 0
        ]
        if missing:
            save(self.meta / "missing.json", missing)
            raise FileNotFoundError(
                f"{self.r}: {len(missing)} missing/empty files, see {self.meta}/missing.json: {missing[:4]}"
            )
        for k, sha in dict(self.ref["hashes"], graph=self.ref["graph_sha256"]).items():
            need(digest(self.paths[k]) == sha, f"Wrong file for historical {k}: {self.paths[k]}")
        stats = self.stats / self.ref["stats"]
        need(digest(self.stats / "A2_matched.npz") == self.ref["alpha_sha256"], "Wrong matched alpha table")
        need(digest(stats) == self.ref["stats_sha256"], "Incompatible regional stats")
        with np.load(stats, allow_pickle=True) as data:
            self.names = list(map(str, data["channel_names"].tolist()))
            self.mean = data["mean"].astype("f4")
            self.std = data["std"].astype("f4")
        self.ch = [self.names.index(v if v != "tp_raw" else "tp_log@sfc") for v in CHANNELS.values()]
        need(
            len(self.names) == 22 and np.all(self.std > 0) and np.isfinite(self.mean).all(), "stats not valid"
        )
        with np.load(self.paths["graph"], allow_pickle=True) as g:
            self.regions = g["eval_region_id"].reshape(-1).astype(int)
            self.nodes = np.flatnonzero(self.regions == 2)
            self.n = len(self.regions)
            need(len(self.nodes) == NODES[self.r] and set(self.regions) == {0, 1, 2}, "Sub-ROI incompatible")
            np.savez(
                self.meta / "nodes.npz",
                indices=self.nodes,
                lat=g["coord_lat"].reshape(-1)[self.nodes],
                lon=g["coord_lon"].reshape(-1)[self.nodes],
                weights=np.full(len(self.nodes), 1.0 / len(self.nodes)),
                mesh_hash=self.ref["mesh"],
            )
        log(self.r, "verified static graph, stats, four checkpoints and 540 shard paths")

    def load(self, s, m):
        import torch

        return torch.load(self.shard(s, m), map_location="cpu", mmap=True, weights_only=False)

    def inspect(self):
        manifest = []
        for n, (s, m) in enumerate(all_months(), 1):
            try:
                a = self.load(s, m)
                times = a["times_unix"].numpy()
                names = a["channel_names"]
                if isinstance(names, str):
                    names = json.loads(names)
                need(list(names) == self.names and a["mesh_hash"] == self.ref["mesh"], "graph/channel order")
                need(
                    a["month_id"] == m
                    and a["split"] == s
                    and tuple(a["values"].shape) == (len(times), 22, self.n),
                    "metadata or shape",
                )
                date = datetime.strptime(m, "%Y-%m")
                core = calendar.monthrange(date.year, date.month)[1] * 4
                need(
                    int(a["core_start_index"]) == 0
                    and int(a["core_end_index"]) == core
                    and len(times) >= core,
                    "core range",
                )
                need(
                    times[0] == int(date.replace(tzinfo=timezone.utc).timestamp())
                    and (np.diff(times) == 21600).all(),
                    "missing or shifted timestamps",
                )
                if s != "train":
                    for j in range(min(core - 1, len(times) - 41)):
                        self.index[s, date + timedelta(hours=6 * (j + 1))] = (m, j)
                manifest.append(
                    [
                        s,
                        m,
                        len(times),
                        str(a["values"].dtype),
                        a.get("data_sha256", ""),
                        self.shard(s, m).stat().st_size,
                    ]
                )
                del a
                if n % 120 == 0:
                    log(self.r, "shard headers", n, "/ 540")
            except Exception as err:
                raise RuntimeError(f"Bad shard {self.shard(s,m)}: {err}") from err
        for s, (times, _) in self.dates.items():
            need(all((s, t) in self.index for t in times), f"Missing {s} windows for {self.r}")
            save(
                self.meta / (s + "_windows.json"),
                [
                    {"origin": t.isoformat(), "month": self.index[s, t][0], "start": self.index[s, t][1]}
                    for t in times
                ],
            )
        f = self.meta / "shards.json"
        if f.exists():
            need(json.loads(f.read_text()) == manifest, "Shard set changed. Use a fresh output directory.")
        save(f, manifest)
        log(self.r, "all timestamps verified against 500 val and 1412 test rows")

    def climate(self):
        out = self.folder / "climatology" / self.r
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "complete.json").exists():
            start = time.monotonic()
            raw = np.zeros((1460, 4, len(self.nodes)), dtype="f8")
            count = np.zeros(1460, dtype=int)
            tmp = out / "sums.tmp.npy"
            if self.full:
                big = np.lib.format.open_memmap(tmp, "w+", dtype="f4", shape=(1460, 22, self.n))
                big[:] = 0
            for year in range(1980, 2014):
                for month in range(1, 13):
                    a = self.load("train", f"{year}-{month:02}")
                    # Only the core month, excluding Feb 29 and the duplicated right context.
                    k = slot(datetime(year, month, 1))
                    size = calendar.monthrange(2001, month)[1] * 4
                    values = a["values"].numpy()
                    for j in range(0, size, 8):
                        v = values[j : min(size, j + 8)]
                        sl = slice(k + j, k + j + len(v))
                        if self.full:
                            big[sl] += v
                        x = v[:, np.array(self.ch)[:, None], self.nodes].astype("f4")
                        x = x * self.std[self.ch, None] + self.mean[self.ch, None]
                        x[:, 3] = np.maximum(np.expm1(x[:, 3]), 0) * 1000
                        raw[sl] += x
                        count[sl] += 1
                    del a, values, v
                log(self.r, "climatology", year, "/ 2013", f"{time.monotonic()-start:.1f}s")
            need((count == 34).all(), "Missing calendar hours in training climatology")
            avg = np.empty(raw.shape, dtype="f4")
            smooth(raw / 34, avg)
            need(np.isfinite(avg).all(), "Invalid climatology")
            np.save(out / "subroi.npy", avg)
            if self.full:
                log(self.r, "smoothing 22-channel full-state climatology")
                for j in range(0, 1460, 4):
                    need(np.isfinite(big[j : j + 4]).all(), "Bad train values")
                    big[j : j + 4] /= 34
                full = np.lib.format.open_memmap(out / "full_state.npy", "w+", dtype="f4", shape=big.shape)
                smooth(big, full)
                full.flush()
                del big, full
                tmp.unlink()
            save(
                out / "complete.json",
                dict(
                    train=[1980, 2013],
                    slots=1460,
                    years_per_slot=34,
                    smooth_days=31,
                    feb29="mean of smoothed Feb 28 and Mar 1",
                    channels=list(CHANNELS),
                    units=["K", "m/s", "m/s", "mm"],
                    full_state="normalised 22 channels (log1p tp in metres)" if self.full else None,
                    seconds=time.monotonic() - start,
                ),
            )
        self.clim = np.load(out / "subroi.npy", mmap_mode="r")
        if self.full:
            self.global_clim = np.load(out / "full_state.npy", mmap_mode="r")

    def models(self):
        import torch, yaml
        from meteomesh.data.graph_static import load_graph_static
        from meteomesh.data.g3_dataset import load_g3_metric_static
        from .kernels import initialise

        torch.set_float32_matmul_precision("high")
        graph = self.paths["graph"]
        sg = load_graph_static(graph)
        metric = load_g3_metric_static(graph)
        need(
            torch.equal(sg["edge_index_base"].long(), metric["edge_index_base"].long()),
            "Inconsistent graph edges",
        )
        dm = SimpleNamespace(
            C=22,
            Tin=2,
            Tout=40,
            N_mesh=self.n,
            channel_names=self.names,
            metric_node_dim=metric["node_metric"].shape[0],
            edge_index_base=metric["edge_index_base"],
            edge_attr_base=metric["edge_attr_base"],
        )
        cfg = {
            k: yaml.safe_load((ROOT / name).read_text(encoding="utf8"))
            for k, name in self.ref["configs"].items()
        }
        for z in cfg.values():
            z["data"]["static_graph_npz"] = str(graph)
        self.static = tuple(
            torch.as_tensor(x, device="cuda", dtype=torch.float32).unsqueeze(0)
            for x in (sg["geo"], sg["pos2d"], metric["node_metric"])
        )
        a1, a3, a4, self.first, self.roll = initialise(dm, graph, cfg, self.paths, torch.device("cuda"))
        self.gates = {"A3": a3, "A4": a4}
        need([int(i) for w in a1.boundary_indices for i in w] == ANC.tolist(), "Wrong anchor windows")
        with np.load(self.stats / "A2_matched.npz") as tab:
            caps, alpha = tab["caps"], tab["matched"]
        need(
            alpha.shape == caps.shape == (5, 2, 22, 3) and ((0 <= alpha) & (alpha <= caps + 1e-7)).all(),
            "Wrong matched coefficients",
        )
        for model in self.gates.values():
            for component in ("backbone", "anchor_head"):
                left, right = [getattr(net, component).state_dict() for net in (a1, model)]
                need(
                    left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left),
                    "Frozen weights mismatch",
                )
            gate = model.correction_gate
            lim = (gate.horizon_max_gate[:, None] * gate.channel_max_gate[None, :]).cpu().numpy()
            need(set(model.apply_at_horizons) == {16, 24, 32, 40}, "Gate horizon mismatch")
            lim[0] = 0
            need(np.allclose(caps, lim[:, None, :, None]), "Inconsistent A2 and gate caps")
        self.alpha = torch.as_tensor(alpha[..., self.regions], dtype=torch.float32, device="cuda")
        self.ones = torch.ones_like(self.alpha)
        self.mean4 = torch.as_tensor(self.mean[self.ch, None], device="cuda")
        self.std4 = torch.as_tensor(self.std[self.ch, None], device="cuda")
        self.cx = torch.tensor(self.ch, device="cuda")[:, None]
        self.nx = torch.tensor(self.nodes, device="cuda")
        log(self.r, "frozen weights and matched A2/A3/A4 constraints verified")

    def window(self, s, t, count):
        import torch

        m, j = self.index[s, t]
        if (s, m) not in self.cache:
            if len(self.cache) >= 3:
                self.cache.popitem(last=False)
            self.cache[s, m] = self.load(s, m)["values"]
        self.cache.move_to_end((s, m))
        return self.cache[s, m][j : j + count].to(device="cuda", dtype=torch.float32).unsqueeze(0)

    def physical(self, y):
        import torch

        x = y[0][:, self.cx, self.nx].float() * self.std4 + self.mean4
        x[:, 3] = torch.expm1(x[:, 3]).clamp_min(0) * 1000
        return x.cpu().numpy()

    def forecast(self, s, i):
        import torch

        times, donors = self.dates[s]
        t = times[i]
        states = self.window(s, t, 42)
        inp = (states[:, :2].contiguous(), *self.static)
        valid = [t + timedelta(hours=6 * k) for k in range(1, 41)]
        c = np.stack([at(self.clim, v) for v in valid])
        pred = {
            "obs": self.physical(states[:, 2:]),
            "clim": c,
            "Pers": c + (self.physical(states[:, 1:2]) - at(self.clim, t)),
        }
        anchors, first = self.first(inp)
        pred["AR"] = self.physical(self.roll(inp, first, anchors))
        pred["ISRA"] = self.physical(self.roll(inp, first, anchors, self.ones))
        pred["Anchors"] = np.full_like(c, np.nan)
        pred["Anchors"][ANC] = self.physical(anchors.flatten(1, 2))
        # One donor's actual 22-channel global windows. Preserve recipient's first block.
        other = (self.window(s, times[donors[i]], 2), *self.static)
        donor, _ = self.first(other)
        pred["NullShuf"] = self.physical(self.roll(inp, first, donor, self.ones))
        gap = np.abs(self.physical(donor.flatten(1, 2)) - pred["NullShuf"][ANC]).mean(axis=(0, 2))
        need((gap <= np.array(list(TOL.values()))).all(), f"Wrong donor state: {gap}")
        if self.full:
            climate = np.stack([at(self.global_clim, valid[j]) for j in ANC])
            cl = torch.as_tensor(climate, device="cuda").reshape_as(anchors)
            pred["NullClim"] = self.physical(self.roll(inp, first, cl, self.ones))
        pred["A2"] = self.physical(self.roll(inp, first, anchors, self.alpha))
        for name, gate in self.gates.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = gate(inp)["y_pred40"]
            pred[name] = self.physical(result)
            del result
        return pred
