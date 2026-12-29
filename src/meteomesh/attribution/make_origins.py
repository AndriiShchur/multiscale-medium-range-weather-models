"""Write the lists of forecast origins and the donor pairs for the shuffled-anchor control (NullShuf).

  python make_origins.py --out origins

Rules (six-hourly origins, 40 steps, two input states):
  - the last verifying time lies in the same period: 2024 for test, 2014-2023 for validation;
  - origins at 00 UTC on the first day of a month are left out, because the earlier input state is in another monthly file;
  - test uses all remaining origins of 2024 (1,412), validation every 29th of 2014-2023.
Donors: one donor origin for all five anchor windows of a forecast. Within each group of equal month and UTC hour the donors
are a permutation, so each origin is used exactly once; validation and test are kept apart; donor and receiver are at least
10 days apart. The rule is deterministic (a shift by about half the group), so no random seed is needed.
Files: test_origins.csv and val_origins.csv (index, origin); test_donors.csv and val_donors.csv
(index, origin, donor_index, donor_origin). Index is the position along the first axis of the .npy files.
Needs Python 3.9 or later, no packages.
"""

import argparse, csv, pathlib
from datetime import datetime, timedelta


def origins(first, last, every=1, steps=40):
    h = timedelta(hours=6)
    t, end, out = datetime(first, 1, 1), datetime(last, 12, 31, 18) - steps * h, []
    while t <= end:
        out.append(t)
        t += h
    return [t for t in out[1::every] if not (t.day == 1 and t.hour == 0)]


def donors(T, gap=timedelta(days=10)):
    groups, D = {}, [None] * len(T)
    for i, t in enumerate(T):
        groups.setdefault((t.month, t.hour), []).append(i)
    for key, g in groups.items():
        n = len(g)
        for s in sorted(range(1, n), key=lambda s: abs(s - n / 2)):
            if all(abs(T[g[k]] - T[g[(k + s) % n]]) >= gap for k in range(n)):
                break
        else:
            raise SystemExit(f"no donor permutation for month {key[0]}, {key[1]:02d} UTC ({n} origins)")
        for k in range(n):
            D[g[k]] = g[(k + s) % n]
    return D


def write_origins(folder):
    folder.mkdir(parents=True, exist_ok=True)

    def f(t):
        return t.strftime("%Y-%m-%dT%H:%M")

    for name, T in (("test", origins(2024, 2024)), ("val", origins(2014, 2023, 29))):
        D = donors(T)
        assert sorted(D) == list(range(len(T)))
        with open(folder / f"{name}_origins.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "origin"])
            w.writerows((i, f(t)) for i, t in enumerate(T))
        with open(folder / f"{name}_donors.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "origin", "donor_index", "donor_origin"])
            w.writerows((i, f(T[i]), d, f(T[d])) for i, d in enumerate(D))
        print(
            f"{name}: {len(T)} origins, {f(T[0])} to {f(T[-1])}; smallest distance to a donor {min(abs(T[i] - T[d]) for i, d in enumerate(D)).days} days"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("outputs/isra/origins"))
    write_origins(parser.parse_args().out)
