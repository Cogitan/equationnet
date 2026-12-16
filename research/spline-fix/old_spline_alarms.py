"""P5's three alarm runs rerun with the 1.3.1 spline: does the spline change any check?
Writes old_spline_alarms.jsonl.

    python old_spline_alarms.py PATH_TO_1.3.1_TEMPLATES

PATH_TO_1.3.1_TEMPLATES: the 1.3.1 release's src/equationnet/templates.py (its SPLINE_DATA
is the one used up to 1.3.1)."""
import json, runpy, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.parents[1] / "research" / "systems")]
from equationnet import templates as T
old = runpy.run_path(sys.argv[1])["SPLINE_DATA"]
assert old != T.SPLINE_DATA and "_choose_lam" not in old
T.SPLINE_DATA = old
import harness
new = {r["key"]: r for r in map(json.loads, (HERE / "systems.jsonl").read_text().splitlines())}
out = []
for key in ["A/S1/9502/50/0.05/random", "A/S6/9500/150/0.01/random", "A/S6/9502/150/0.01/random"]:
    _, case, seed, n, pct, split = key.split("/")
    r = harness.run(case, int(seed), int(n), float(pct), split=split)
    a = new[key]
    same = {k: r[k] == a[k] for k in ("any_warn", "system_warn", "named")}
    same["held_out_warned"] = r["held_out"]["warned"] == a["held_out"]["warned"]
    same["shape"] = {tg: r["shape"][tg]["warned"] == a["shape"][tg]["warned"] for tg in r["shape"]}
    same["equation_fit_score"] = r["models"]["equation_fit"] == a["models"]["equation_fit"]
    rec = dict(key=key, old_any_warn=r["any_warn"], old_held_out=r["held_out"], old_spline=r["models"]["spline"],
               new_spline=a["models"]["spline"], same=same)
    out.append(rec); print(json.dumps(rec, default=float))
(HERE / "old_spline_alarms.jsonl").write_text("".join(json.dumps(x, default=float) + "\n" for x in out))
