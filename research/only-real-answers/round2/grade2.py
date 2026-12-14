"""Round 2 grading, frozen with PREREG-R2.md before any validation or fresh-seed run.

    python grade2.py            # grades same_* (3001-3003), val_* (4001-4003), fresh_* (7001-7003)
    python grade2.py dev        # development table only (1997-1999)
"""
import json
import os
import sys

YARD = 18          # wrong equations the 1.5x line caught on 3001-3003 (PREREG-R1.md)
MAX_FALSE = 1      # false alarms allowed per 36 right-equation datasets, per seed set
SETS = {"same": "3001-3003", "val": "4001-4003", "fresh": "7001-7003"}


def load(tag):
    rows = []
    for s in ("150_1pct", "50_5pct"):
        p = f"{tag}_{s}.jsonl"
        if os.path.exists(p):
            rows += [json.loads(line) for line in open(p, encoding="utf-8")]
    return rows


def count(rows, arm):
    key = "warn" + arm
    right = [r for r in rows if r["kind"] == "correct"]
    wrong = [r for r in rows if r["kind"] == "incomplete"]
    fa = sum(bool(r.get(key)) for r in right)
    ca = sum(bool(r.get(key)) for r in wrong)
    t3 = sum(bool(r.get(key)) for r in wrong if r["case"] == "T3")
    by = {}
    for r in wrong:
        k = f"{r['n']}/{round(r['noise'] * 100)}%"
        by[k] = by.get(k, 0) + bool(r.get(key))
    notok = sum(r.get("status") != "ok" or (arm == "U" and r.get("statusU") != "ok") for r in rows)
    return fa, len(right), ca, len(wrong), t3, by, notok


def table(tag):
    rows = load(tag)
    out = {}
    for arm in ("R", "U"):
        fa, nr, ca, nw, t3, by, notok = count(rows, arm)
        out[arm] = (fa, nr, ca, nw)
        print(f"  {tag:5} arm {arm}: right eq. warned {fa}/{nr}, wrong eq. warned {ca}/{nw} {by}, "
              f"linear drag {t3}/6, fits not ok {notok}")
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "dev":
        table("dev")
        sys.exit()
    res = {tag: table(tag) for tag in SETS}
    for arm in ("R", "U"):
        fails = []
        for tag, seeds in SETS.items():
            fa, nr, ca, nw = res[tag][arm]
            if nr != 36 or nw != 30:
                fails.append(f"{seeds}: incomplete records ({nr}, {nw})")
            if fa > MAX_FALSE:
                fails.append(f"{seeds}: {fa} false alarms")
        for tag in ("same", "fresh"):
            ca = res[tag][arm][2]
            if ca <= YARD:
                fails.append(f"{SETS[tag]}: caught {ca}/30, needs > {YARD}")
        print(f"arm {arm}:", "PASS" if not fails else "FAIL", "; ".join(fails))
