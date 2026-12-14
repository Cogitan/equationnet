"""Exploratory (not preregistered): answers only from non-loose models, loose models kept
as yardsticks for the incomplete note. Computed from the P1 records."""
import json, sys
LOOSE = ("pinn", "poly_physics")
ORDER = ["equation_fit", "poly_physics", "pinn", "poly", "spline", "nn"]
for p in sys.argv[1:]:
    rs = [json.loads(l) for l in open(p, encoding="utf-8")]
    def yard_best(r):
        t = [c for c in r["today"]["tied"] if c not in LOOSE]
        return min(t, key=ORDER.index) if t else r["drop"]["lowest"]
    if "kind" not in rs[0]:
        for r in rs:
            print(p, r["case"], r["equation"], r["split"], "today", r["today"]["best"], "yard", yard_best(r), "warn", r["today"]["warn"])
        continue
    right = [r for r in rs if r["kind"] == "correct"]; inc = [r for r in rs if r["kind"] == "incomplete"]
    print(p, "right: classical", sum(yard_best(r) == "equation_fit" for r in right), "/36, FA",
          sum(r["today"]["warn"] for r in right), "| incomplete caught", sum(r["today"]["warn"] for r in inc),
          "/30 | loose returned", sum(yard_best(r) in LOOSE for r in rs),
          "| picks differ from drop", sum(yard_best(r) != r["drop"]["best"] for r in rs))
    for r in right:
        if r["today"]["warn"] or yard_best(r) != "equation_fit":
            print("   right-eq oddity:", r["case"], r["split"], r["seed"], "best", yard_best(r), "warn", r["today"]["warn"], "tied", r["today"]["tied"])
