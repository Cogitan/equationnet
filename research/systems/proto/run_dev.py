"""K0 (graded: 150 points, 1%) and the 50-point, 5% development look (not graded), S1-S5,
development seeds, final prototype."""
import platform
platform._wmi_query = lambda *a, **k: (_ for _ in ()).throw(OSError())
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import proto, make_data as md
for n, pct, dest in [(150, 0.01, "k0.jsonl"), (50, 0.05, "dev_50_5pct.jsonl")]:
    (proto.HERE / dest).unlink(missing_ok=True)
    for case in ["S1", "S2", "S3", "S4", "S5"]:
        for seed in md.SEEDS_DEV:
            rec = proto.run(case, seed, n, pct)
            with open(proto.HERE / dest, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(n, case, seed, f"stat {rec['stat']:.2f}", "PASS" if rec["b3_pass"] else "FAIL",
                  f"{rec['secs']}s", flush=True)
