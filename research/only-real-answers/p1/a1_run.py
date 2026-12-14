"""P1 amendment A1: the yardstick version, as built into fit.py, on fresh seeds 6001-6003.

"today" is the same fit viewed with the yardstick marks removed (the pre-A1 behaviour).

    python a1_run.py out.jsonl --n 150 --noise 0.01 --seeds 6001,6002,6003
    python a1_run.py out.jsonl --real
"""
import platform

platform._wmi_query = lambda *a, **k: (_ for _ in ()).throw(OSError("wmi disabled"))

import argparse  # noqa: E402
import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "bench/incomplete"))
from validate import make, truth  # noqa: E402


def summary(res):
    if not res.ranked:
        return dict(best=None)
    b = res.best
    return dict(best=b.name, best_is_yardstick=b.yardstick, tied=[c.name for c in res.tied],
                lowest=res.ranked[0].name, warn=bool(res.equation_notes()), best_rmse=b.holdout_rmse,
                flagged=sorted(n.split(":")[0] for n in res.constant_notes() + res.disagreement_notes()),
                yardsticks=[c.name for c in res.candidates.values() if c.yardstick])


def one(eq, data, split):
    import equationnet as en
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        r = en.fit(eq, data, split=split, holdout=0.2, verbose=False)
    old = dataclasses.replace(r, candidates={k: dataclasses.replace(c, yardstick=False)
                                             for k, c in r.candidates.items()})
    rec = dict(a1=summary(r), today=summary(old))
    with contextlib.redirect_stdout(io.StringIO()):
        r.table()                       # the table must render
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def run_synth(out, n, noise, seeds):
    jobs = [(c, "correct", truth(c)[4]) for c in ["T1", "T3", "N1", "T4", "T5", "T6"]] + \
           [(c, "incomplete", truth(c)[3]) for c in ["T1", "T3", "T4", "T5", "T6"]]
    with open(out, "a", encoding="utf-8") as fh:
        for case, kind, eq in jobs:
            for split in ("random", "forecast"):
                for seed in seeds:
                    t, u = make(case, seed, n, noise)
                    rec = dict(case=case, kind=kind, equation=eq, split=split, seed=seed, n=n,
                               noise=noise, **one(eq, {"t": t, "u": u}, split))
                    print(case, kind, split, seed, rec["today"]["best"], "->", rec["a1"]["best"],
                          "warn", rec["today"]["warn"], rec["a1"]["warn"], rec["seconds"], "s", flush=True)
                    fh.write(json.dumps(rec, default=float) + "\n")


def run_real(out):
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "bench/real"))
    from datasets import DATASETS
    with open(out, "a", encoding="utf-8") as fh:
        for name, d in DATASETS.items():
            for eq in d["equations"]:
                for split in ("random", "forecast"):
                    rec = dict(case=name, equation=eq, split=split,
                               **one(eq, {"t": d["t"], "u": d["u"]}, split))
                    print(name, eq, split, rec["today"]["best"], "->", rec["a1"]["best"], flush=True)
                    fh.write(json.dumps(rec, default=float) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--seeds", default="6001,6002,6003")
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    if a.real:
        run_real(a.out)
    else:
        run_synth(a.out, a.n, a.noise, [int(s) for s in a.seeds.split(",")])
