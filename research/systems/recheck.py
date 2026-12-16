"""Recheck of the stage-4 fix (PLAN.md, amendment A3): fresh seeds, then R1-R4.

    python recheck.py run       36 fresh runs + 6 identity reruns (resumable), recheck/*.jsonl
    python recheck.py grade     grades R1-R4, writes recheck/grades.txt
"""
import json
import sys
from pathlib import Path

import harness
import numpy as np
from equationnet.fit import _split

HERE = Path(__file__).resolve().parent
OUT = HERE / "recheck"
SIZES = [(150, 0.01), (50, 0.05)]
POOL = range(9400, 9500)


def fresh():
    """Per right system and size, the first 3 seeds from 9400 whose split holds out row 0."""
    runs = []
    for case in harness.RIGHT:
        for n, pct in SIZES:
            t = np.linspace(0, 1, n)            # the split depends on n and the seed only
            seeds = [s for s in POOL if not _split(t.reshape(-1, 1), t, ["t"], "random", 0.2, s,
                                                     time="t")[0][0]][:3]
            runs += [(case, s, n, pct) for s in seeds]
    return runs


def _done(path):
    if not path.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def run():
    OUT.mkdir(exist_ok=True)
    jobs = [("F", c, s, n, p, "all") for c, s, n, p in fresh()]
    jobs += [("I", c, 9201, 150, 0.01, ["poly", "spline", "equation_fit"]) for c in harness.RIGHT]
    path = OUT / "recheck.jsonl"
    done = _done(path)
    for tag, case, seed, n, pct, models in jobs:
        key = f"{tag}/{case}/{seed}/{n}/{pct}"
        if key in done:
            continue
        try:
            rec = harness.run(case, seed, n, pct, models=models)
            rec["error"] = None
        except Exception as exc:
            rec = dict(case=case, seed=seed, n=n, pct=pct, error=f"{type(exc).__name__}: {exc}")
        rec["key"] = key
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        print(key, rec.get("secs"), rec.get("models"), flush=True)


def _close(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-300)


def grade():
    recs = _done(OUT / "recheck.jsonl")
    F = [r for k, r in recs.items() if k.startswith("F/")]
    I = [r for k, r in recs.items() if k.startswith("I/")]
    stored = _done(HERE / "validation" / "block_A.jsonl")
    lines = [f"recheck (PLAN.md amendment A3): {len(F)} fresh runs, {len(I)} identity reruns", ""]
    fin = sum(1 for r in F if not r.get("error") and isinstance(r["models"].get("equation_fit"), float))
    warn = sum(1 for r in F if r.get("any_warn"))
    b3 = sum(1 for r in F if r.get("b3") is True)
    left = [r["key"] for r in F if r.get("left_out")]
    lines.append(f"R1 equation fit finishes: {fin}/{len(F)} (need >= 35/36): {'PASS' if fin >= 35 else 'FAIL'}")
    lines.append(f"R2 false alarms: {warn}/{len(F)} (need <= 2): {'PASS' if warn <= 2 else 'FAIL'}")
    lines.append(f"R3 search finds the best fit: {b3}/{len(F)} (need >= 35): {'PASS' if b3 >= 35 else 'FAIL'}")
    bad = []
    for r in I:
        s = stored[f"A/{r['case']}/9201/150/0.01"]
        for m in ["poly", "spline", "equation_fit"]:
            if not _close(r["models"][m], s["models"][m]):
                bad.append(f"{r['case']} {m}: {r['models'][m]} vs {s['models'][m]}")
        for k, (v, se) in r.get("consts", {}).items():
            if not (_close(v, s["consts"][k][0]) and _close(se, s["consts"][k][1])):
                bad.append(f"{r['case']} {k}: {v}+-{se} vs {s['consts'][k]}")
    lines.append(f"R4 identity with stored validation records: {len(I) - len({b.split()[0] for b in bad})}/{len(I)} "
                 f"runs match: {'PASS' if not bad and len(I) == 6 else 'FAIL'}")
    lines += [f"   {b}" for b in bad]
    lines.append("")
    lines.append(f"runs with a held-out point left out: {len(left)} of {len(F)}" + (f": {', '.join(left)}" if left else ""))
    for r in F:
        if r.get("left_out"):
            lines += [f"   {r['key']}: {nt}" for nt in r["notes"] if "left out" in nt]
    misses = [r for r in F if r.get("error") or r.get("any_warn") or r.get("b3") is not True]
    if misses:
        lines += ["", "misses:"] + [f"   {r['key']}: models {r.get('models')}, warn {r.get('any_warn')}, "
                                   f"b3 {r.get('b3')}, stat {r.get('stat')}, error {r.get('error')}" for r in misses]
    lines.append("")
    lines.append("equation fit held-out score (noise units), fresh runs: median "
                 f"{np.median([r['models']['equation_fit'] for r in F if isinstance(r['models'].get('equation_fit'), float)]):.3f}")
    txt = "\n".join(lines) + "\n"
    (OUT / "grades.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    {"run": run, "grade": grade}[sys.argv[1]]()
