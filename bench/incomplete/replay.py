"""How the warning's thresholds were set (TESTPLAN.md, "equation may be incomplete"):
for every recorded run where the tie rule (as recorded by the version that ran it) left
the classical fit out, the ratio of its held-out error to the lowest model's (the table's
numbers: with cross-validation, the mean over folds) and the number of held-out points.

    python bench/incomplete/replay.py
"""
import glob
import json
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent.parent


def errors(m):
    if "fold_errors" in m:
        return np.concatenate([np.asarray(x) for x in m["fold_errors"]])
    return np.asarray(m["errors"])


for pattern in ["results_run8_s*.jsonl", "real/results_a.jsonl", "real/results_b.jsonl"]:
    for path in sorted(glob.glob(str(BENCH / pattern))):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            ef = r["models"].get("equation_fit")
            if not ef or ef["status"] != "ok":
                continue
            ok = {k: v for k, v in r["models"].items() if v["status"] == "ok"}
            low = min(ok, key=lambda k: ok[k]["score"])
            if low == "equation_fit" or "equation_fit" in r["tied"]:
                continue
            a = errors(ef)
            ratio = ef["score"] / ok[low]["score"]
            name = r.get("problem") or f'{r["dataset"]} {r["equation"]}'
            print(f"{name:45s} {r['split']:8s} seed {r.get('seed', '-')!s:2s} lowest {low:12s} "
                  f"{len(a):3d} points  ratio {ratio:5.2f}")
