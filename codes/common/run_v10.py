"""
Thesis v10: UAM-AD without the gate (--trace_fusion concat), one call graph per sample on every dataset, S = z1 + z2.
Runs everything in one go, one process at a time; a step whose result exists is skipped, so the same command resumes.

  1. SN: rebuild data/sn with one call graph per window (preprocess_sn.py, make_sn_sessions.py) and check that every
     other field equals the old data (--old_sn). Any difference stops the run.
  2. Dataset by dataset, the lightest first: train UAM-AD once per seed (train/unlabel/val are the same for every test
     file, so one model serves them all), then score it, and the stored UAC-AD checkpoints, on every test file
     (rescore_item10.py). After SN: ART, Eadro and OrEdge again on SN, because they read the call graph too.
  3. Cost of UAM-AD (measure_cost.py).

data/<dataset> of the RCAEval sets is only read. data/sn must not be the old folder: the old one goes to --old_sn.

Usage:
  python run_v10.py --out_dir D:/ClaudeWork/phase3/v10 --item8 D:/ClaudeWork/phase3/item8 --old_sn D:/UAM-AD/data/sn --sn_data_root D:/AnoMod/SN_data
Results: <out_dir>/{train,score,comp,cost}, progress in <out_dir>/status.txt, table: aggregate_item10.py
"""
import argparse
import glob
import os
import pickle
import subprocess
import sys
import time

import numpy as np

import rescore_item10 as RS

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["sn", "rcaeval_re3_ob", "rcaeval_re3_tt", "rcaeval_re2_ob", "rcaeval_re2_tt"]


def smallest_test(ds):
    """run.py needs a test file while training; the scores that count come from rescore_item10.py."""
    files = glob.glob(os.path.join(RS.DATA, ds, "scenarios", "test_*.pkl")) if ds == "sn" else \
        [os.path.join(RS.DATA, ds, f"test_{sc}.pkl") for sc in RS.DATASETS[ds][1]]
    return min(files, key=os.path.getsize)


def compare_sn(old, new):
    """Every pkl of the two SN folders must hold the same windows in the same order with the same fields, except trace_adj."""
    def same(x, y):
        return x.keys() == y.keys() and all(
            k == "trace_adj" or (np.array_equal(x[k], y[k]) if isinstance(x[k], np.ndarray) else x[k] == y[k]) for k in x)

    changed = total = 0
    names = ["train.pkl", "unlabel.pkl", "val.pkl", "meta.pkl"] + [os.path.join("scenarios", os.path.basename(f)) for f in glob.glob(os.path.join(old, "scenarios", "test_*.pkl"))]
    assert len(names) == 16, f"{len(names) - 4} scenario files in {old}, expected 12"
    for name in names:
        a, b = (pickle.load(open(os.path.join(d, name), "rb")) for d in (old, new))
        if name == "meta.pkl":
            assert a == b, name
            continue
        assert list(a) == list(b), f"{name}: different windows"
        bad = [k for k in a if not same(a[k], b[k])]
        assert not bad, f"{name}: {len(bad)} windows differ in a field other than trace_adj"
        total += len(a)
        changed += sum(not np.array_equal(a[k]["trace_adj"], b[k]["trace_adj"]) for k in a)
    graphs = [g["trace_adj"] for g in pickle.load(open(os.path.join(new, "train.pkl"), "rb")).values()]
    for g in graphs:
        assert set(np.unique(g)) <= {0.0, 1.0} and (np.diag(g) == 1).all()
    assert any(not np.array_equal(g, g.T) for g in graphs), "the new graphs are not directed"
    # the old data hold one graph from all Normal_Baseline traces, the train windows are cut from the same traces: together they must give (nearly) the same edges
    static, union = next(iter(pickle.load(open(os.path.join(old, "train.pkl"), "rb")).values()))["trace_adj"], np.max(graphs, axis=0)
    union = np.maximum(union, union.T)   # the old graph has no direction
    n_edges = lambda g: int((np.maximum(g, g.T).sum() - len(g)) / 2)   # pairs of services that call each other
    assert (union <= static).all() and n_edges(union) >= 0.9 * n_edges(static), f"train graphs together have {n_edges(union)} edges, the old static graph {n_edges(static)}"
    return (f"{total} windows equal except the graph; graph changed in {changed}; edges per train window {min(map(n_edges, graphs))}..{max(map(n_edges, graphs))}, "
            f"together {n_edges(union)}, old static graph {n_edges(static)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--item8", required=True, help="UAC-AD checkpoints")
    ap.add_argument("--old_sn", required=True)
    ap.add_argument("--sn_data_root", required=True)
    ap.add_argument("--datasets", nargs="+", default=ORDER)
    a = ap.parse_args()
    for d in ("train", "score", "comp", "cost", "logs"):
        os.makedirs(os.path.join(a.out_dir, d), exist_ok=True)
    train_dir, score_dir = os.path.join(a.out_dir, "train"), os.path.join(a.out_dir, "score")

    failed = []

    def log(msg):
        with open(os.path.join(a.out_dir, "status.txt"), "a", encoding="utf-8") as f:
            f.write(time.strftime("%m-%d %H:%M:%S ") + msg + "\n")

    def run(tag, script, *args, cwd=HERE):
        log(f"START {tag}")
        t0 = time.time()
        with open(os.path.join(a.out_dir, "logs", tag.replace(" ", "_") + ".log"), "w", encoding="utf-8") as fh:
            rc = subprocess.call([sys.executable, script, *map(str, args)], stdout=fh, stderr=subprocess.STDOUT, cwd=cwd,
                                 env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        log(f"{'OK' if rc == 0 else f'FAIL rc={rc}'} {tag} [{time.time() - t0:.0f}s]")
        if rc:
            failed.append(tag)
        return rc == 0

    if "sn" in a.datasets:
        sn = os.path.join(RS.DATA, "sn")
        assert os.path.realpath(sn) != os.path.realpath(a.old_sn), "data/sn would overwrite --old_sn"
        if not os.path.isfile(os.path.join(sn, "sessions.pkl")):
            ok = run("sn preprocess", "preprocess_sn.py", "--sn_data_root", a.sn_data_root, "--output_dir", sn) and \
                run("sn sessions", "make_sn_sessions.py", "--sn_data_root", a.sn_data_root, "--data_dir", sn)
            assert ok, "SN data could not be rebuilt, see logs"
        try:
            log("sn check: " + compare_sn(a.old_sn, sn))
        except AssertionError as e:
            log(f"STOPPED, sn check failed: {e}")
            raise

    for ds in a.datasets:
        ns = RS.DATASETS[ds][0]
        for seed in RS.SEEDS:
            if RS.checkpoint_dir(train_dir, ds, "uamad", "", seed) is None:
                run(f"train {ds} seed{seed}", os.path.join(RS.CODES, "run.py"),
                    *RS.run_py_args(ds, ns, smallest_test(ds), os.path.join(train_dir, ds, "uamad")),
                    "--run_start", seed, "--run_end", seed + 1, cwd=RS.CODES)
        run(f"score {ds}", "rescore_item10.py", "--datasets", ds, "--item8", a.item8, "--uamad", train_dir, "--out_dir", score_dir)
        n_res = len(glob.glob(os.path.join(score_dir, ds, "*", "*", "seed*.json")))
        log(f"{ds}: {n_res}/{len(RS.DATASETS[ds][1]) * len(RS.DATASETS[ds][2]) * len(RS.SEEDS)} scores")
        if ds == "sn":
            for model in ("art", "eadro", "oredge"):
                for seed in RS.SEEDS:
                    run(f"{model} sn seed{seed}", "run_phase3_item9.py", "--model", model, "--seed", seed, "--datasets", "sn",
                        "--out_dir", os.path.join(a.out_dir, "comp"))

    for ds in a.datasets:
        tests = [f"{ds}:test_{sc}" for sc in RS.DATASETS[ds][1]]
        run(f"cost {ds}", "measure_cost.py", "--all", "--models", "uamad", "--datasets", *tests, "--repeat", 30 if ds == "sn" else 1,
            "--uamad", train_dir, "--out", os.path.join(a.out_dir, "cost"))
    log(f"ALL DONE, {len(failed)} failed steps: {failed}")


if __name__ == "__main__":
    main()
