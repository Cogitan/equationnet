"""Grade amendment A1 (PREREG-P1.md).

    python grade_a1.py a1_150_1pct.jsonl a1_50_5pct.jsonl a1_real.jsonl pytest_a1.log
"""
import json
import re
import sys

import numpy as np


def rows(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def main(synth, real, log):
    ok_all = True
    for p in synth:
        rs = rows(p)
        right = [r for r in rs if r["kind"] == "correct"]
        inc = [r for r in rs if r["kind"] == "incomplete"]
        c_t = sum(r["today"]["best"] == "equation_fit" for r in right)
        c_a = sum(r["a1"]["best"] == "equation_fit" for r in right)
        fa_t = sum(r["today"]["warn"] for r in right)
        fa_a = sum(r["a1"]["warn"] for r in right)
        k_t = sum(r["today"]["warn"] for r in inc)
        k_a = sum(r["a1"]["warn"] for r in inc)
        yard = sum(bool(r["a1"]["best_is_yardstick"]) for r in rs)
        loose_today = sum(r["today"]["best"] in ("pinn", "poly_physics") for r in rs)
        s1 = c_a >= c_t and fa_a <= fa_t
        s2 = k_a >= k_t
        s3 = yard == 0
        ok_all &= s1 and s2 and s3
        print(f"== {p} (n={rs[0]['n']}, {len(rs)} datasets)")
        print(f"  A1-S1 right eqs: classical {c_a}/36 (today {c_t}); incomplete note {fa_a}/36 "
              f"(today {fa_t}) -> {'PASS' if s1 else 'FAIL'}")
        print(f"  A1-S2 incomplete eqs: note {k_a}/30 (today {k_t}) -> {'PASS' if s2 else 'FAIL'}")
        print(f"  A1-S3 yardstick returned: {yard} (today a loose curve was returned in "
              f"{loose_today}) -> {'PASS' if s3 else 'FAIL'}")
        moved = {}
        ratio = []
        for r in rs:
            if r["today"]["best"] in ("pinn", "poly_physics"):
                moved[r["a1"]["best"]] = moved.get(r["a1"]["best"], 0) + 1
                ratio.append(r["a1"]["best_rmse"] / r["today"]["best_rmse"])
        if ratio:
            print(f"  where today returned a loose curve: now {moved}; held-out error ratio median "
                  f"{np.median(ratio):.2f}, max {max(ratio):.2f}")
        other = sum(r["a1"]["best"] != r["today"]["best"] for r in rs
                    if r["today"]["best"] not in ("pinn", "poly_physics"))
        print(f"  picks changed where today was not a loose curve: {other}")
    rr = rows(real)
    same = [r for r in rr if r["a1"]["flagged"] == r["today"]["flagged"]]
    s4 = len(same) == len(rr)
    print(f"A1-S4 real data: constant warnings equal today's in {len(same)}/{len(rr)} -> "
          f"{'PASS' if s4 else 'FAIL'}")
    for r in rr:
        if r["a1"]["best"] != r["today"]["best"] or r["a1"]["flagged"] != r["today"]["flagged"]:
            print(f"   {r['case']} {r['equation']} {r['split']}: pick {r['today']['best']} -> "
                  f"{r['a1']['best']}, flagged {r['today']['flagged']} -> {r['a1']['flagged']}, "
                  f"warn {r['today']['warn']} -> {r['a1']['warn']}")
    tail = open(log, encoding="utf-8", errors="replace").read().strip().splitlines()[-1]
    s5 = bool(re.search(r"\d+ passed", tail)) and "failed" not in tail and "error" not in tail
    print(f"A1-S5 test suite: {tail} -> {'PASS' if s5 else 'FAIL'}")
    print("\nA1:", "SHIPS (S1-S3 pass)" if ok_all else "DOES NOT SHIP (S1-S3)",
          "| S4", "PASS" if s4 else "FAIL", "| S5", "PASS" if s5 else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1:-2], sys.argv[-2], sys.argv[-1])
