"""Development look (PLAN.md stage 1, review item 7): S5's v noise estimate at 50 points, 5%."""
import platform
platform._wmi_query = lambda *a, **k: (_ for _ in ()).throw(OSError())
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import make_data as md
from proto import noise_diff4
for n, pct in [(50, 0.05), (150, 0.01)]:
    for case in ["S5", "S2"]:
        rows = []
        for seed in md.SEEDS_DEV:
            d, tr, sig = md.make(case, seed, n, pct)
            rows.append({k: noise_diff4(d[k]) / sig[k] for k in sig})
        print(n, pct, case, {k: [round(r[k], 2) for r in rows] for k in rows[0]})
