"""
Aggregate the results of rescore_item10.py (item 10) the way the item-8/9 tables do: per seed the mean over the scenarios of a dataset, then mean +- population std over the seeds.
Prints, per dataset, UAM-AD and UAC-AD, and the HR@k of the four service rankings of UAM-AD; on SN also ART, Eadro and OrEdge (trained again by run_v10.py).

Usage:  python aggregate_item10.py [--out_dir D:/ClaudeWork/phase3/v10]
"""
import argparse
import glob
import json
import os

import numpy as np

SEEDS = range(5)
ORDER = ["rcaeval_re2_ob", "rcaeval_re3_ob", "rcaeval_re2_tt", "rcaeval_re3_tt", "sn"]
METRICS = ["f1", "auroc", "auprc", "oracle_f1_nopa"]
RANKINGS = ["current", "trace", "kpi", "sum"]


def load_new(out_dir, ds, model):
    """{scenario: {seed: json}}"""
    res = {}
    for f in glob.glob(os.path.join(out_dir, ds, model, "*", "seed*.json")):
        j = json.load(open(f))
        res.setdefault(j["scenario"], {})[j["seed"]] = j
    return res


def load_comp(comp_dir, model):
    """The competitors trained again on SN by run_v10.py, in the form of load_new."""
    res = {}
    for f in glob.glob(os.path.join(comp_dir, model, "sn", "seed*.json")):
        j = json.load(open(f))
        for name, t in j["tests"].items():
            res.setdefault(name, {})[j["seed"]] = dict(t, oracle_f1_nopa=t["oracle_f1"])
    return res


def dataset_mean(per_scenario, getter):
    """per seed: mean over scenarios; returns (mean, std) over seeds, or None if a seed is missing in every scenario."""
    vals = []
    for s in SEEDS:
        v = [getter(sc[s]) for sc in per_scenario.values() if s in sc and getter(sc[s]) is not None]
        if v:
            vals.append(np.mean(v))
    return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else None


def fmt(x):
    return "–" if x is None else f"{x[0]:.3f}±{x[1]:.3f}".replace(".", ",")


def row(label, res):
    cells = [dataset_mean(res, lambda j, k=k: j.get(k)) for k in METRICS]
    print(f"{label:12s} | " + " | ".join(f"{fmt(c):>14s}" for c in cells) + f" | {len(res):4d} | {max((c[2] for c in cells if c), default=0)}")


def hr_row(label, res, rca):
    cells = [dataset_mean(res, lambda j, k=k: rca(j).get(k)) for k in ("hr1", "hr3", "hr5")]
    print(f"   {label:9s} | " + " | ".join(f"{fmt(c):>14s}" for c in cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=r"D:\ClaudeWork\phase3\v10")
    a = ap.parse_args()
    for ds in ORDER:
        res = {m: load_new(os.path.join(a.out_dir, "score"), ds, m) for m in ("uamad", "uacad")}
        if not res["uamad"]:
            continue
        comp = {m: load_comp(os.path.join(a.out_dir, "comp"), m) for m in ("art", "eadro", "oredge")} if ds == "sn" else {}
        print(f"\n=== {ds}")
        print(f"{'model':12s} | " + " | ".join(f"{m:>14s}" for m in METRICS) + " | scen | seeds")
        for m, r in {**res, **comp}.items():
            row(m, r)
        print("service ranking (HR@1 / HR@3 / HR@5, all anomalous samples with a known service):")
        for r in RANKINGS:
            hr_row(r, res["uamad"], lambda j, r=r: j["rca"][r] if "rca" in j else {})
        for m, r in comp.items():
            hr_row(m, r, lambda j: j["rca"])
