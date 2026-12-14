"""P1: are PINN and Polynomial + equation answers walled (converted to exact solutions) or dropped?

For every dataset: the default fit (all models, holdout 0.2, as the 1.2.0 validation).
Then, for the PINN and the physics polynomial, their fitted constants are handed to the
classical fit as known values (known=), so it fits only the start values: the result is
an exact solution of the typed equation with that model's constants, trained on the same
training points and scored on the same held-out points (same split and seed).

Three versions of the result are scored from the same fits:
  today : as returned now
  wall  : PINN and physics polynomial replaced by their exact-solution versions
  drop  : PINN and physics polynomial removed
For each: the pick, the tied set, whether the "equation may be incomplete" note fires,
and the pick's held-out error.

    python p1_run.py out.jsonl --n 150 --noise 0.01 --seeds 5001,5002,5003
    python p1_run.py out.jsonl --real
"""
import platform

platform._wmi_query = lambda *a, **k: (_ for _ in ()).throw(OSError("wmi disabled"))

import argparse
import contextlib
import dataclasses
import io
import json
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "bench/incomplete"))
from validate import make, truth  # same cases and generator as the 1.2.0 validation

LOOSE = ("pinn", "poly_physics")


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def summary(res):
    if not res.ranked:
        return dict(best=None)
    b = res.best
    return dict(best=b.name, tied=[c.name for c in res.tied], lowest=res.ranked[0].name,
                warn=bool(res.equation_notes()), best_rmse=b.holdout_rmse,
                flagged=sorted(n.split(":")[0] for n in res.constant_notes() + res.disagreement_notes()),
                best_params={k: float(v) for k, v in (b.params or {}).items()})


def one(eq, data, split, known=None):
    import equationnet as en
    t0 = time.time()
    r = quiet(en.fit, eq, data, split=split, holdout=0.2, known=known, verbose=False)
    ef = r.candidates.get("equation_fit")
    rec = dict(today=summary(r), eqfit=None, conv={})
    if ef is not None and ef.ok:
        rec["eqfit"] = dict(train=ef.train_rmse, hold=ef.holdout_rmse, params=ef.params)
    wall = dict(r.candidates)
    for m in LOOSE:
        c = r.candidates.get(m)
        if c is None or not c.ok:
            wall.pop(m, None)
            rec["conv"][m] = dict(status=c.status if c else "absent")
            continue
        info = dict(own_train=c.train_rmse, own_hold=c.holdout_rmse, params=dict(c.params))
        if r.equation.ufuncs or set(c.params) != set(r.equation.params):
            # an unknown function or a missing constant cannot be handed over as known values
            wall.pop(m, None)
            info["status"] = "cannot convert"
        else:
            kn = dict(known or {}, **{p: float(v) for p, v in c.params.items()})
            rc = quiet(en.fit, eq, data, split=split, holdout=0.2, known=kn,
                       models=["equation_fit"], verbose=False)
            cc = rc.candidates["equation_fit"]
            info.update(status=cc.status, ex_train=cc.train_rmse, ex_hold=cc.holdout_rmse)
            if cc.ok:
                wall[m] = dataclasses.replace(cc, name=m, title=c.title + " -> exact",
                                              params=dict(c.params), param_se={})
            else:
                wall.pop(m, None)
        rec["conv"][m] = info
    rec["wall"] = summary(dataclasses.replace(r, candidates=wall))
    rec["drop"] = summary(dataclasses.replace(
        r, candidates={k: v for k, v in r.candidates.items() if k not in LOOSE}))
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
                    print(case, kind, split, seed, rec["today"]["best"], "->", rec["wall"]["best"],
                          "/", rec["drop"]["best"], rec["seconds"], "s", flush=True)
                    fh.write(json.dumps(rec, default=float) + "\n")


def run_real(out):
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "bench/real"))
    from datasets import DATASETS  # the real-data sets of FINDINGS_REAL.md
    with open(out, "a", encoding="utf-8") as fh:
        for name, d in DATASETS.items():
            for eq in d["equations"]:
                for split in ("random", "forecast"):
                    rec = dict(case=name, equation=eq, split=split,
                               **one(eq, {"t": d["t"], "u": d["u"]}, split))
                    print(name, eq, split, rec["today"]["best"], "->", rec["wall"]["best"], "/",
                          rec["drop"]["best"], flush=True)
                    fh.write(json.dumps(rec, default=float) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--seeds", default="5001,5002,5003")
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    if a.real:
        run_real(a.out)
    else:
        run_synth(a.out, a.n, a.noise, [int(s) for s in a.seeds.split(",")])
