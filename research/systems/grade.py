"""Grade the stage 3 records against PLAN.md's frozen bars."""
import json, statistics
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
A = [json.loads(l) for l in open(HERE / "validation/block_A.jsonl", encoding="utf-8")]
B = [json.loads(l) for l in open(HERE / "validation/block_B.jsonl", encoding="utf-8")]
R = [f"S{i}" for i in range(1, 7)]; W = [f"W{i}" for i in range(1, 7)]
right = [d for d in A if d["case"] in R]
wrong150 = [d for d in A if d["case"] in W and d["n"] == 150]
wrong50 = [d for d in A if d["case"] in W and d["n"] == 50]
fc = [d for d in B if d["key"].startswith("B/forecast")]
cov = [d for d in B if d["key"].startswith("B/cov")]
U = [d for d in B if d["key"].startswith("B/U")]
out = []
def say(s): out.append(s); print(s)
fin = sum(bool(d.get("finished")) for d in right)
say(f"B1 validation: {fin}/36 right runs finish (bar >= 35): {'PASS' if fin >= 35 else 'FAIL'}")
for s in R:
    f = sum(bool(d.get("finished")) for d in cov if d["case"] == s)
    say(f"B1 coverage {s}: {f}/20 (bar >= 19): {'PASS' if f >= 19 else 'FAIL'}")
b3 = sum(d.get("b3") is True for d in right)
say(f"B3 validation: {b3}/36 (bar >= 35): {'PASS' if b3 >= 35 else 'FAIL'}; truth check {sum(d.get('truth_check') is True for d in right)}/36; returned differs from lowest {sum(d.get('returned_is_lowest') is False for d in right)}")
for s in R:
    g = [d for d in cov if d["case"] == s]
    k = sum(d.get("b3") is True for d in g)
    say(f"B3 coverage {s}: {k}/20 (bar >= 19): {'PASS' if k >= 19 else 'FAIL'}; max stat {max(d.get('stat', np.nan) for d in g):.2f}")
k = sum(d.get("b3") is True for d in U)
say(f"B3 condition U: {k}/20 (bar >= 19): {'PASS' if k >= 19 else 'FAIL'}")
bar2 = {"S1": 9, "S2": 6, "S3": 7, "S4": 6, "S5": 9, "S6": 14}
def cover(g, name, bar):
    z = [v for d in g if d.get("z") for v in d["z"].values() if v is not None and np.isfinite(v)]
    nint = sum(len(d.get("z") or {}) for d in g)
    miss = sum(abs(v) > 1.96 for v in z) + (nint - len(z))   # an undefined SE counts as a miss
    rms = float(np.sqrt(np.mean(np.square(z)))) if z else float("nan")
    cv = 1 - miss / nint if nint else float("nan")
    ok = miss <= bar and not (cv > 0.98 and rms < 0.7)
    say(f"B2 {name}: {miss}/{nint} misses of +-1.96 SE (bar <= {bar}), coverage {cv:.1%}, RMS z {rms:.2f}: {'PASS' if ok else 'FAIL'}")
for s in R:
    cover([d for d in cov if d["case"] == s], s, bar2[s])
cover(U, "condition U", 9)
warn = [d["key"] for d in right if d.get("any_warn")]
say(f"B4: {len(warn)}/36 right runs warn (bar <= 2): {'PASS' if len(warn) <= 2 else 'FAIL'} {warn}")
c = sum(d["system_warn"] for d in wrong150)
say(f"B5: {c}/18 incomplete runs warn at system level, 150/1% (bar >= 16): {'PASS' if c >= 16 else 'FAIL'}")
c50 = sum(d["system_warn"] for d in wrong50)
say(f"B5 reported, 50/5%: {c50}/18 warn; held-out 1.5x line alone {sum(d['held_out'].get('warned', False) for d in wrong50)}/18")
listed = {"W1": {"R"}, "W2": {"I"}, "W3": {"x1"}, "W5": {"v"}, "W6": {"z"}}
def named_ok(d):
    n = set(d["named"])
    return bool(n) and n <= {"A", "B"} if d["case"] == "W4" else n == listed[d["case"]]
k = sum(named_ok(d) for d in wrong150)
say(f"B6: {k}/18 name the listed equation and no other (bar >= 15): {'PASS' if k >= 15 else 'FAIL'} misses {[(d['case'], d['seed'], d['named']) for d in wrong150 if not named_ok(d)]}")
say(f"B6 reported, 50/5%: {sum(named_ok(d) for d in wrong50)}/18; forecast split 150/1%: {sum(named_ok(d) for d in fc if d['case'] in W)}/18")
def b7(g):
    a = b = 0
    rows = []
    for d in g:
        m = d["models"]; ef = m.get("equation_fit")
        dom = [v for k, v in m.items() if k in ("poly", "spline", "nn") and isinstance(v, (int, float))]
        ok1 = isinstance(ef, (int, float)) and ef <= 1.5
        ok2 = isinstance(ef, (int, float)) and dom and ef < min(dom)
        a += ok1; b += ok2
        rows.append((d["case"], d["seed"], ef if isinstance(ef, str) else round(ef, 2), round(min(dom), 2) if dom else None))
    return a, b, rows
a, b, rows = b7([d for d in fc if d["case"] in R])
say(f"B7: classical forecast error <= 1.5 noise units in {a}/18 (bar >= 15), below best data-only in {b}/18 (bar >= 15): {'PASS' if a >= 15 and b >= 15 else 'FAIL'}")
say("    " + "; ".join(f"{c} {s}: {e} vs {m}" for c, s, e, m in rows))
a, b, rows = b7([d for d in fc if d["case"] in W])
say(f"B7 control (incomplete systems, same split): <= 1.5 in {a}/18, below best data-only in {b}/18")
say("    " + "; ".join(f"{c} {s}: {e} vs {m}" for c, s, e, m in rows))
for s in R:
    t150 = [d["secs"] for d in right if d["case"] == s and d["n"] == 150]
    t50 = [d["secs"] for d in right if d["case"] == s and d["n"] == 50]
    tw = [d["secs"] for d in wrong150 if d["case"] == "W" + s[1:]]
    say(f"B9 {s}: median default fit {statistics.median(t150):.1f} s at 150 points, {statistics.median(t50):.1f} s at 50; W{s[1:]} {statistics.median(tw):.1f} s")
nr = [v for d in right for v in d["noise_ratio"].values()]
say(f"noise estimate / true sigma, right runs: 150 points {min(v for d in right if d['n']==150 for v in d['noise_ratio'].values()):.2f}-{max(v for d in right if d['n']==150 for v in d['noise_ratio'].values()):.2f}; 50 points {min(v for d in right if d['n']==50 for v in d['noise_ratio'].values()):.2f}-{max(v for d in right if d['n']==50 for v in d['noise_ratio'].values()):.2f}")
(HERE / "validation" / "grades.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
