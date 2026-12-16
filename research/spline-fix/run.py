"""The spline fix's recheck (PLAN.md in this folder). Fresh seeds only.

    python run.py single      132 single-equation fits, seeds 3101-3103 (resumable)
    python run.py systems     block A (72) and block B (36), seeds 9500-9502 (resumable)
    python run.py grade       P1 and P3-P7, writes grades.txt
"""
import platform
platform._wmi_query = lambda *a, **k: (_ for _ in ()).throw(OSError())   # WMI hang guard
import contextlib
import io
import json
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "bench" / "incomplete"), str(ROOT / "research" / "systems")]
warnings.filterwarnings("ignore")

import numpy as np                                          # noqa: E402
from scipy.integrate import solve_ivp                       # noqa: E402
from scipy.interpolate import make_smoothing_spline         # noqa: E402

import equationnet as en                                    # noqa: E402
from equationnet import templates as T                      # noqa: E402
from equationnet.fit import _split                          # noqa: E402
import validate as V                                        # noqa: E402

SEEDS_1 = [3101, 3102, 3103]
SEEDS_S = [9500, 9501, 9502]
SIZES = [(150, 0.01), (50, 0.05)]
RIGHT_1 = ["T1", "T3", "N1", "T4", "T5", "T6"]
WRONG_1 = ["T1", "T3", "T4", "T5", "T6"]


def _done(path):
    if not path.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def _append(path, rec):
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")


def single_jobs():
    jobs = [(c, "correct", V.truth(c)[4]) for c in RIGHT_1] + [(c, "incomplete", V.truth(c)[3]) for c in WRONG_1]
    return [(n, nz, c, k, eq, sp, s) for n, nz in SIZES for c, k, eq in jobs
            for sp in ("random", "forecast") for s in SEEDS_1]


def single():
    path = HERE / "single.jsonl"
    done = _done(path)
    for n, nz, case, kind, eq, split, seed in single_jobs():
        key = f"{n}/{nz}/{case}/{kind}/{split}/{seed}"
        if key in done:
            continue
        t, u = V.make(case, seed, n, nz)
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            r = en.fit(eq, {"t": t, "u": u}, split=split, holdout=0.2, verbose=False)
        ef = r.candidates.get("equation_fit")
        rec = dict(key=key, case=case, kind=kind, equation=eq, split=split, seed=seed, n=n, noise=nz,
                   warn=r.equation_notes(), lowest=r.ranked[0].name, tied=[x.name for x in r.tied],
                   best=r.best.name, ranked=[(x.name, x.holdout_rmse) for x in r.ranked],
                   eqfit_status=ef.status if ef else None, seconds=round(time.time() - t0, 1))
        _append(path, rec)
        print(key, "WARN" if rec["warn"] else "-", rec["best"], rec["seconds"], flush=True)


def systems_jobs():
    import harness
    cases = harness.RIGHT + harness.WRONG
    return ([("A", c, s, n, p, "random") for c in cases for n, p in SIZES for s in SEEDS_S] +
            [("B", c, s, 150, 0.01, "forecast") for c in cases for s in SEEDS_S])


def systems():
    import harness
    path = HERE / "systems.jsonl"
    done = _done(path)
    for block, case, seed, n, pct, split in systems_jobs():
        key = f"{block}/{case}/{seed}/{n}/{pct}/{split}"
        if key in done:
            continue
        try:
            rec = harness.run(case, seed, n, pct, split=split)
            rec["error"] = None
        except Exception as exc:
            rec = dict(case=case, seed=seed, n=n, pct=pct, split=split, error=f"{type(exc).__name__}: {exc}")
        rec.update(key=key, block=block)
        _append(path, rec)
        print(key, rec.get("secs"), rec.get("best"), rec.get("system_warn"), flush=True)


# ---- P1: the spline alone, old and new, same training points ----------------------------

_NEW = {}
exec("import numpy as np\n" + T.SPLINE_DATA, _NEW)


def old_spline(x, y, xt):
    lo, span = x.min(), x.max() - x.min()
    return make_smoothing_spline((x - lo) / span, y)((xt - lo) / span)


def new_spline(x, y, xt):
    return _NEW["predict"](_NEW["train"](x[:, None], y), xt[:, None])


def p1_rows():
    import make_data as md
    rows = []
    for n, nz, case, kind, eq, split, seed in single_jobs():
        if kind != "correct":            # the data do not depend on the typed equation
            continue
        rhs, y0, Tend, _, _ = V.truth(case)
        t, u = V.make(case, seed, n, nz)
        clean = solve_ivp(rhs, (0, Tend), y0, t_eval=t, rtol=1e-10, atol=1e-12).y[0]
        sd = nz * (clean.max() - clean.min())
        tr, te = _split(t[:, None], u, ["t"], split, 0.2, 0, time="t")
        o = np.sqrt(np.mean((old_spline(t[tr], u[tr], t[te]) - u[te]) ** 2)) / sd
        w = np.sqrt(np.mean((new_spline(t[tr], u[tr], t[te]) - u[te]) ** 2)) / sd
        rows.append(dict(where="single", key=f"{n}/{case}/{split}/{seed}", split=split, old=o, new=w))
    for block, case, seed, n, pct, split in systems_jobs():
        data, truth, sigma = md.make(case, seed, n, pct, held_out_ok=True)
        t = np.asarray(data["t"], float)
        tr, te = _split(t[:, None], t, ["t"], split, 0.2, seed, time="t")
        for tg in [k for k in data if k != "t"]:
            y = np.asarray(data[tg], float)
            o = np.sqrt(np.mean((old_spline(t[tr], y[tr], t[te]) - y[te]) ** 2)) / sigma[tg]
            w = np.sqrt(np.mean((new_spline(t[tr], y[tr], t[te]) - y[te]) ** 2)) / sigma[tg]
            rows.append(dict(where="systems", key=f"{block}/{case}/{seed}/{n}/{tg}", split=split, old=o, new=w))
    return rows


def grade():
    out = []
    say = out.append

    rows = p1_rows()
    (HERE / "p1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    rnd = [r for r in rows if r["split"] == "random"]
    ratio = np.array([r["new"] / r["old"] for r in rnd])
    worse = int(np.sum(ratio > 1.2))
    p1 = worse <= 0.05 * len(rnd) and np.median(ratio) <= 1.0
    say(f"P1 spline alone, random split: {len(rnd)} (dataset, quantity) pairs; new > 1.2x old in {worse} "
        f"(bar <= {0.05 * len(rnd):.1f}); median new/old {np.median(ratio):.3f} (bar <= 1.0): "
        f"{'PASS' if p1 else 'FAIL'}")
    say(f"   reported: new more than 2x better in {int(np.sum(ratio < 0.5))}; worst new/old {ratio.max():.3f}")
    for where in ("single", "systems"):
        rr = np.array([r["new"] / r["old"] for r in rnd if r["where"] == where])
        say(f"   {where}: {len(rr)} pairs, median {np.median(rr):.3f}, >1.2x {int(np.sum(rr > 1.2))}, "
            f"<0.5x {int(np.sum(rr < 0.5))}")
    fc = np.array([r["new"] / r["old"] for r in rows if r["split"] == "forecast"])
    say(f"   reported, forecast split: {len(fc)} pairs, median new/old {np.median(fc):.3f}, "
        f"new > 1.2x old in {int(np.sum(fc > 1.2))}, new < old/1.2 in {int(np.sum(fc < 1 / 1.2))}")

    s1 = list(_done(HERE / "single.jsonl").values())
    if len(s1) < len(single_jobs()):
        say(f"P3/P4 single equations: only {len(s1)} of {len(single_jobs())} fits recorded")
    right = [r for r in s1 if r["kind"] == "correct"]
    wrong150 = [r for r in s1 if r["kind"] == "incomplete" and r["n"] == 150]
    wrong50 = [r for r in s1 if r["kind"] == "incomplete" and r["n"] == 50]
    rw, ww = sum(bool(r["warn"]) for r in right), sum(bool(r["warn"]) for r in wrong150)
    p3 = rw <= 2 and ww >= 12 and len(right) == 72 and len(wrong150) == 30
    say(f"P3 single equations: right warn {rw} of {len(right)} (bar <= 2 of 72); wrong at 150 warn {ww} "
        f"of {len(wrong150)} (bar >= 12 of 30): {'PASS' if p3 else 'FAIL'}")
    say(f"   reported: wrong at 50 warn {sum(bool(r['warn']) for r in wrong50)} of {len(wrong50)}")
    old = []
    for f in ("fresh_150_1pct.jsonl", "fresh_50_5pct.jsonl"):
        old += [json.loads(x) for x in (ROOT / "bench" / "incomplete" / f).read_text(encoding="utf-8").splitlines()]
    say("P4 single equations, the classical fit (reported): returned / tied, not returned / beaten, not tied")
    for label, rs, base in (("new spline, seeds 3101-3103", s1, None), ("old spline, 1.2.0 fresh 3001-3003", old, None)):
        for kind in ("correct", "incomplete"):
            k = [r for r in rs if r["kind"] == kind]
            low = sum(r["lowest"] == "equation_fit" for r in k)
            tied = sum(r["lowest"] != "equation_fit" and "equation_fit" in r["tied"] for r in k)
            spl = sum(r["lowest"] == "spline" for r in k)
            say(f"   {label}, {kind}: {len(k)} fits; classical lowest {low}, tied {tied}, beaten "
                f"{len(k) - low - tied}; spline lowest {spl}")

    sy = list(_done(HERE / "systems.jsonl").values())
    if len(sy) < len(systems_jobs()):
        say(f"P5-P7 systems: only {len(sy)} of {len(systems_jobs())} runs recorded")
    errs = [r["key"] for r in sy if r.get("error")]
    if errs:
        say(f"   errors: {errs}")
    A = [r for r in sy if r["block"] == "A" and not r.get("error")]
    B = [r for r in sy if r["block"] == "B" and not r.get("error")]
    rightA = [r for r in A if r["case"].startswith("S")]
    fa = sum(bool(r["any_warn"]) for r in rightA)
    p5 = fa <= 2 and len(rightA) == 36
    say(f"P5 systems, no false alarms: any check warns in {fa} of {len(rightA)} right runs (bar <= 2 of 36): "
        f"{'PASS' if p5 else 'FAIL'}")
    w150 = [r for r in A if r["case"].startswith("W") and r["n"] == 150]
    w50 = [r for r in A if r["case"].startswith("W") and r["n"] == 50]
    c150 = sum(bool(r["system_warn"]) for r in w150)
    p6 = c150 >= 16 and len(w150) == 18
    say(f"P6 systems, catches: {c150} of {len(w150)} wrong runs at 150/1% warn at system level (bar >= 16 of 18): "
        f"{'PASS' if p6 else 'FAIL'}")
    say(f"   reported: 50/5% {sum(bool(r['system_warn']) for r in w50)} of {len(w50)}")

    def b7(rs):
        ok = [r for r in rs if isinstance(r["models"].get("equation_fit"), float)]
        small = sum(r["models"]["equation_fit"] <= 1.5 for r in ok)
        below = sum(r["models"]["equation_fit"] < min(v for m, v in r["models"].items()
                                                      if m != "equation_fit" and isinstance(v, float)) for r in ok)
        return small, below, len(ok)
    small, below, k = b7([r for r in B if r["case"].startswith("S")])
    nB = sum(r["case"].startswith("S") for r in B)
    p7 = small >= 15 and below >= 15 and nB == 18
    say(f"P7 systems, the equations help (forecast): classical <= 1.5 noise units in {small} of {nB}; below the "
        f"best data-only model in {below} of {nB} (bars >= 15 of 18 each): {'PASS' if p7 else 'FAIL'}")
    ws, wb, wk = b7([r for r in B if r["case"].startswith("W")])
    say(f"   control W1-W6: <= 1.5 in {ws} of {wk}; below best data-only in {wb} of {wk}")
    spl_best = sum(r.get("best") == "spline" for r in A + B)
    say(f"   reported: spline returned in {spl_best} of {len(A) + len(B)} system runs")
    text = "\n".join(out) + "\n"
    (HERE / "grades.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    {"single": single, "systems": systems, "grade": grade}[sys.argv[1]]()
