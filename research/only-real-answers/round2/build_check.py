"""Build check for the leftover-shape warning as shipped (fit.py _shape_check), at the
product default holdout=0.2 (round 2 used 0.02). New seeds 8001-8003, never used before.
Bar (BUILD-CHECK.md, frozen before the run): at most 1 of 36 right equations flagged (both sizes
together); more than 18 of 30 wrong equations caught.

    python build_check.py build_150_1pct.jsonl --n 150 --noise 0.01
    python build_check.py build_50_5pct.jsonl --n 50 --noise 0.05
"""
import platform
platform._wmi_query = lambda *a, **k: (_ for _ in ()).throw(OSError("wmi disabled"))
import argparse, contextlib, io, json, sys, time  # noqa: E402,E401
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "src"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "bench/incomplete"))
import equationnet as en  # noqa: E402
from validate import make, truth  # noqa: E402

CASES, WRONG, SEEDS = ["T1", "T3", "N1", "T4", "T5", "T6"], ["T1", "T3", "T4", "T5", "T6"], [8001, 8002, 8003]

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--n", type=int); ap.add_argument("--noise", type=float)
a = ap.parse_args()
jobs = [(c, "correct", truth(c)[4]) for c in CASES] + [(c, "incomplete", truth(c)[3]) for c in WRONG]
with open(a.out, "w", encoding="utf-8") as fh:
    for case, kind, eq in jobs:
        for seed in SEEDS:
            t, u = make(case, seed, a.n, a.noise)
            t0 = time.time()
            with contextlib.redirect_stdout(io.StringIO()):
                r = en.fit(eq, {"t": t, "u": u}, models=["equation_fit"], verbose=False)
            rec = dict(case=case, kind=kind, seed=seed, noise=a.noise, **{"n": a.n, **(r.shape or {"status": "none"})},
                       warn=bool(r.shape_notes()), seconds=round(time.time() - t0, 1))
            print(case, kind, seed, rec.get("ratio"), rec.get("p"), rec["warn"], flush=True)
            fh.write(json.dumps(rec) + "\n")
