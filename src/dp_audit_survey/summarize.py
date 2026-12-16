"""Collect every result.json into tables: audits (eps lower bounds), then training runs.

    uv run dp summary                          # one row per run, under outputs/ and multirun/
    uv run dp summary --group                  # mean +- sd over seeds of identical settings
    uv run dp summary multirun/audit/blackbox --csv results.csv
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(dirs):
    """(audit rows, train rows). Results written before the task field existed are audits."""
    rows, trains = [], []
    for d in dirs:
        for p in sorted(Path(d).rglob("result.json")):
            r = json.loads(p.read_text())
            if r.get("task") == "train":
                trains.append(dict(run=str(p.parent), setting=r["label"], claimed=r["claim"]["eps"],
                                   seed=r["seed"], val_acc=r["val_acc"], secs=r["train_secs"]))
                continue
            rows.append(dict(run=str(p.parent), audit=r["audit"], kind=r["kind"], setting=r["label"],
                             claimed=r["claim"]["eps"], seed=r["seed"], bounds=r["bounds"],
                             reused=bool(r.get("scores_from"))))
    return rows, trains


def train_table(trains, group):
    if group:
        g = defaultdict(list)
        for t in trains:
            g[(t["setting"], round(t["claimed"], 3))].append(t["val_acc"])
        body = [[s, f"{c:.3f}", len(v), f"{np.mean(v):.4f} +- {np.std(v):.4f}"] for (s, c), v in sorted(g.items())]
        return table(["training", "claimed", "seeds", "val acc"], body)
    body = [[t["setting"], f"{t['claimed']:.3f}", t["seed"], f"{t['val_acc']:.4f}", t["secs"], t["run"]]
            for t in sorted(trains, key=lambda t: (t["setting"], t["claimed"], t["seed"], t["run"]))]
    return table(["training", "claimed", "seed", "val acc", "secs", "run"], body)


def _fmt(v, claimed):
    return "-" if v is None else f"{v:.3f}" + (" !" if v > claimed + 1e-9 else "")


def table(header, body):
    w = [max(len(str(x)) for x in col) for col in zip(header, *body)]
    line = lambda row: "  ".join(str(x).ljust(n) for x, n in zip(row, w))
    return "\n".join([line(header), line(["-" * n for n in w])] + [line(r) for r in body])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dp summary", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*", default=["outputs", "multirun"])
    ap.add_argument("--group", action="store_true", help="aggregate over seeds")
    ap.add_argument("--csv", help="also write the rows to this file")
    args = ap.parse_args(argv)

    rows, trains = load([d for d in args.dirs if Path(d).exists()])
    if not rows and not trains:
        print("no result.json found under", ", ".join(args.dirs))
        return
    if trains:
        print(train_table(trains, args.group) + "\n")
    if not rows:
        return
    names = sorted({k for r in rows for k in r["bounds"]})
    key = lambda r: (r["audit"], r["setting"], round(r["claimed"], 3))

    if args.group:
        # one entry per seed: a rescored run adds bounds to its seed, it is not a new sample
        groups = defaultdict(lambda: defaultdict(dict))
        for r in sorted(rows, key=lambda r: r["run"]):                 # later runs win
            groups[key(r)][r["seed"]].update({k: v for k, v in r["bounds"].items() if v is not None})
        header = ["audit", "setting", "claimed", "seeds"] + names
        body = []
        for (audit, setting, claimed), by_seed in sorted(groups.items()):
            cells = []
            for n in names:
                v = np.array([b[n] for b in by_seed.values() if n in b])
                cells.append("-" if len(v) == 0 else
                             f"{v.mean():.3f} +- {v.std():.3f} (n={len(v)}, {np.sum(v > claimed + 1e-9)} over)")
            body.append([audit, setting, f"{claimed:.3f}", len(by_seed)] + cells)
    else:
        header = ["audit", "setting", "claimed", "seed"] + names + ["run"]
        body = [[r["audit"], r["setting"], f"{r['claimed']:.3f}", r["seed"]]
                + [_fmt(r["bounds"].get(n), r["claimed"]) for n in names]
                + [r["run"] + (" (rescored)" if r["reused"] else "")]
                for r in sorted(rows, key=lambda r: (key(r), r["seed"], r["run"]))]
    print(table(header, body))
    print("\nEach column is a separate lower bound; do not take the max across columns as one bound."
          "\n'!' / 'over': the bound exceeds the claimed eps: a violation, or (E2-GDP, E4-gaussian on"
          "\na non-Gaussian mechanism) a false alarm from a family assumption.")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["run", "audit", "kind", "setting", "claimed", "seed"] + names)
            for r in rows:
                wr.writerow([r["run"], r["audit"], r["kind"], r["setting"], r["claimed"], r["seed"]]
                            + [r["bounds"].get(n) for n in names])


if __name__ == "__main__":
    main()
