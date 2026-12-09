"""Validation of the "equation may be incomplete" warning (Result.equation_notes), TESTPLAN.md.

Six right equations and five wrong ones, default fit() (all
models, cv=1, holdout 0.2), random and forecast splits. Only u is measured; Gaussian
noise with SD = NOISE x the clean signal's range.

    python validate.py out.jsonl --n 150 --noise 0.01 --seeds 3001,3002,3003
    python validate.py out.jsonl --n 50 --noise 0.05 --seeds 3001,3002,3003

Development run: seeds 1997-1999 (the default). Validation: seeds 3001-3003.
    python validate.py --report note_150_1pct.jsonl note_50_5pct.jsonl
"""
import argparse
import contextlib
import io
import json
import time

import numpy as np
from scipy.integrate import solve_ivp

SEEDS = [1997, 1998, 1999]
LINEAR_SPRING = "u'' + c*u' + k*u = 0"


def truth(case):
    """(right-hand side, start, end time, typed incomplete equation, right equation)."""
    def osc(f, c):
        return lambda t, s: [s[1], -c * s[1] - f(s[0])]
    return {
        "T1": (osc(lambda u: u + u ** 3, 0.3), [1.5, 0.0], 10.0, LINEAR_SPRING,
               "u'' + c*u' + k*u + b*u**3 = 0"),
        "T3": (lambda t, s: [9.81 - 0.1 * s[0] - 0.05 * s[0] * abs(s[0])], [0.0], 8.0,
               "u' = g0 - a*u", "u' = g - a*u - b*u*abs(u)"),
        "N1": (lambda t, s: [0.8 * s[0] * (1 - s[0] / 10)], [0.5], 12.0, None, "u' = r*u*(1 - u/K)"),
        "T4": (osc(lambda u: 3.0 * np.tanh(2.0 * u), 0.3), [1.5, 0.0], 10.0, LINEAR_SPRING,
               "u'' + c*u' + a*tanh(b*u) = 0"),
        "T5": (osc(lambda u: 4.0 * np.sin(u), 0.1), [2.8, 0.0], 10.0, LINEAR_SPRING,
               "u'' + c*u' + k*sin(u) = 0"),
        "T6": (lambda t, s: [-2.0 * s[0] / (0.5 + s[0])], [5.0], 5.0, "u' = -k*u", "u' = -V*u/(K + u)"),
    }[case]


def make(case, seed, n, noise):
    rhs, y0, T, _, _ = truth(case)
    t = np.linspace(0, T, n)
    clean = solve_ivp(rhs, (0, T), y0, t_eval=t, rtol=1e-10, atol=1e-12).y[0]
    sd = noise * (clean.max() - clean.min())
    return t, clean + sd * np.random.default_rng(seed).standard_normal(n)


def run(out, n, noise, seeds=SEEDS):
    import equationnet as en
    jobs = [(c, "correct", truth(c)[4]) for c in ["T1", "T3", "N1", "T4", "T5", "T6"]] + \
           [(c, "incomplete", truth(c)[3]) for c in ["T1", "T3", "T4", "T5", "T6"]]
    with open(out, "a", encoding="utf-8") as fh:
        for case, kind, eq in jobs:
            for split in ("random", "forecast"):
                for seed in seeds:
                    t, u = make(case, seed, n, noise)
                    t0 = time.time()
                    with contextlib.redirect_stdout(io.StringIO()):
                        r = en.fit(eq, {"t": t, "u": u}, split=split, holdout=0.2, verbose=False)
                    ef = r.candidates.get("equation_fit")
                    rec = dict(case=case, kind=kind, equation=eq, split=split, seed=seed, n=n, noise=noise,
                               warn=r.equation_notes(), lowest=r.ranked[0].name, tied=[x.name for x in r.tied],
                               ranked=[(x.name, round(x.holdout_rmse, 5)) for x in r.ranked],
                               eqfit_status=ef.status if ef else None,
                               eqfit_params=ef.params if ef and ef.ok else None,
                               seconds=round(time.time() - t0, 1))
                    print(case, kind, split, seed, "WARN" if rec["warn"] else "-", rec["lowest"], flush=True)
                    fh.write(json.dumps(rec, default=str) + "\n")


def report(paths):
    for p in paths:
        rows = [json.loads(line) for line in open(p, encoding="utf-8")]
        print(p)
        for kind in ("correct", "incomplete"):
            rs = [r for r in rows if r["kind"] == kind]
            print(f"  {kind}: warned {sum(bool(r['warn']) for r in rs)} of {len(rs)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report(a.files) if a.report else run(a.files[0], a.n, a.noise, [int(x) for x in a.seeds.split(',')])
