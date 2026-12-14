"""Grade the P1 round against PREREG-P1.md.

    python grade_p1.py val_150_1pct.jsonl val_50_5pct.jsonl real.jsonl
"""
import json
import sys

import numpy as np

LOOSE = ("pinn", "poly_physics")


def rows(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def beats(r):
    """A loose model's exact solution trains below 0.98x the classical fit (D-a)."""
    ef = r.get("eqfit")
    if not ef:
        return False
    return any(c.get("status") == "ok" and c.get("ex_train", np.inf) < 0.98 * ef["train"]
               for c in r["conv"].values())


def main(synth, real):
    allr = [r for p in synth for r in rows(p)]
    da = sum(beats(r) for r in allr)
    print(f"D-a: loose exact solution trains <0.98x classical in {da} of {len(allr)} fresh datasets "
          f"(WALL if >= 7)")
    for r in allr:
        if beats(r):
            print("   ", r["case"], r["kind"], r["split"], r["seed"], r["n"],
                  {m: round(c.get("ex_train", np.nan) / r["eqfit"]["train"], 3)
                   for m, c in r["conv"].items() if "ex_train" in c})
    rr = rows(real)
    db = []
    for r in rr:
        t, w, d = (set(r[v].get("flagged", [])) for v in ("today", "wall", "drop"))
        kept_by_wall_lost_by_drop = (t & w) - d
        print(f"  real {r['case']:<12} {r['equation']:<26} {r['split']:<8} "
              f"pick {r['today']['best']}->{r['wall']['best']}/{r['drop']['best']}  "
              f"flagged today {sorted(t)} wall {sorted(w)} drop {sorted(d)}")
        if kept_by_wall_lost_by_drop:
            db.append((r["case"], r["equation"], r["split"], sorted(kept_by_wall_lost_by_drop)))
    print(f"D-b: warnings kept by wall and lost by drop: {db or 'none'}")
    choice = "wall" if da >= 7 or db else "drop"
    print(f"\nDECISION: {choice.upper()}\n")

    for p in synth:
        rs = rows(p)
        n = rs[0]["n"]
        right = [r for r in rs if r["kind"] == "correct"]
        inc = [r for r in rs if r["kind"] == "incomplete"]
        today_classical = sum(r["today"]["best"] == "equation_fit" for r in right)
        ch_classical = sum(r[choice]["best"] == "equation_fit" for r in right)
        fa = sum(r[choice]["warn"] for r in right)
        s1 = ch_classical >= min(36, today_classical) and fa == 0
        caught_today = sum(r["today"]["warn"] for r in inc)
        caught = sum(r[choice]["warn"] for r in inc)
        s2 = caught >= caught_today - 2
        loose_today = sum(r["today"]["best"] in LOOSE for r in rs)
        loose_curve = sum(r[choice]["best"] in LOOSE for r in rs) if choice == "drop" else 0
        print(f"== {p} (n={n})")
        print(f"  S1 right eqs: classical returned {ch_classical}/36 (today {today_classical}), "
              f"incomplete note {fa}/36 -> {'PASS' if s1 else 'FAIL'}")
        print(f"  S2 incomplete eqs: note fires {caught}/30 (today {caught_today}) -> "
              f"{'PASS' if s2 else 'FAIL'}")
        print(f"  S3 loose curves returned: {loose_curve} (today {loose_today} of {len(rs)}) -> "
              f"{'PASS' if loose_curve == 0 else 'FAIL'}")
        ratio = [r[choice]["best_rmse"] / r["today"]["best_rmse"] for r in rs
                 if r["today"]["best"] in LOOSE and r[choice].get("best_rmse")]
        picks = {}
        for r in rs:
            if r["today"]["best"] in LOOSE:
                picks[r[choice]["best"]] = picks.get(r[choice]["best"], 0) + 1
        if ratio:
            print(f"  where today returned a loose curve: now {picks}; held-out error ratio "
                  f"median {np.median(ratio):.2f}, max {max(ratio):.2f}")
        for m in LOOSE:
            g = [r["conv"][m]["ex_hold"] / r["conv"][m]["own_hold"] for r in rs
                 if r["conv"].get(m, {}).get("status") == "ok"]
            gi = [r["conv"][m]["ex_hold"] / r["conv"][m]["own_hold"] for r in inc
                  if r["conv"].get(m, {}).get("status") == "ok"]
            print(f"  {m}: exact-solution / own held-out error, median {np.median(g):.2f} all, "
                  f"{np.median(gi):.2f} incomplete eqs")
        print(f"  mean seconds per dataset (whole record): {np.mean([r['seconds'] for r in rs]):.1f}")


if __name__ == "__main__":
    main(sys.argv[1:-1], sys.argv[-1])
