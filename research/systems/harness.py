"""The systems validation harness (PLAN.md, stages 2-3): one record per run of the package's
en.fit on a case from make_data.py, with everything the bars need.

    python harness.py dev [models]          development seeds, S1-S5 and W1-W5, 150 points 1%
    python harness.py one CASE SEED N PCT [split] [models]
    python harness.py validate A|B          stage 3 only (STAGE = 3): block A = the 72
                                            random-split default fits; block B = the 36
                                            forecast fits, 120 coverage fits, 20 condition U

Validation seeds and S6/W6 are refused here until stage 3 (make_data.py also refuses the
held-out cases).
"""
import platform
platform._wmi_query = lambda *a, **k: (_ for _ in ()).throw(OSError())   # WMI hang guard
import json
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np                     # noqa: E402

import make_data as md                 # noqa: E402
import equationnet as en               # noqa: E402

STAGE = 3                              # validation run (Dylan: "Yes, commit and run", 2026-12-14)


def _state_key(name):
    """Package state name (x1_t) -> make_data's (x1')."""
    base, _, ts = name.partition("_")
    return base + "'" * len(ts) if ts and set(ts) == {"t"} else name


def run(case, seed, n=150, pct=0.01, split="random", models="all", holdout=0.2):
    if STAGE < 3 and (seed not in md.SEEDS_DEV or case in md.HELD_OUT):
        raise RuntimeError("development seeds and cases only before stage 3")
    data, truth, sigma = md.make(case, seed, n, pct, held_out_ok=STAGE >= 3)
    t0 = time.time()
    r = en.fit(md.typed(case), data, known=truth["known"], models=models, split=split,
               holdout=holdout, seed=seed, verbose=False)
    secs = time.time() - t0
    ck = r.checks()
    rec = dict(case=case, seed=seed, n=n, pct=pct, split=split, secs=round(secs, 1),
               noise_ratio={tg: r.sigma[tg] / sigma[tg] for tg in r.system.targets},
               held_out=ck["held_out"],
               shape={tg: v for tg, v in ck["leftover_shape"].items()},
               local={tg: v for tg, v in ck["which_equation"].items()},
               named=r.named(),
               system_warn=bool(ck["held_out"]["warned"] or any(v["warned"] for v in ck["leftover_shape"].values())),
               any_warn=bool(ck["held_out"]["warned"] or any(v["warned"] for v in ck["leftover_shape"].values())
                             or r.named()),
               models={c.name: (c.holdout_rmse if c.ok else c.status) for c in r.candidates.values()},
               per_target={c.name: c.target_rmse for c in r.candidates.values() if c.ok},
               best=r.best.name if r.ranked else None,
               left_out=sum(1 for nt in r.notes if "left out of every model's score" in nt),
               notes=list(r.notes))
    ef = r.candidates.get("equation_fit")
    if ef is None or not ef.ok:
        rec["b3"] = None
        return rec
    rec["consts"] = {k: [v, se] for k, (v, se) in r.constants.items()}
    rec["truth"] = truth["consts"]
    rec["z"] = {k: (v - truth["consts"][k]) / se if se and np.isfinite(se) and se > 0 else None
                for k, (v, se) in r.constants.items() if k in truth["consts"]}
    # B3: the search against an oracle started at the truth, same training points and weights
    ns, st = ef.parts[0]
    if r.folds != 1 or case.startswith("W"):       # B3 is for right systems
        rec["b3"] = None
        return rec
    from equationnet.fit import _split
    t, Y = r._data
    X = t.reshape(-1, 1)
    tr, _ = _split(X, t, ["t"], split, holdout, seed, time="t")
    Xt, Yt = X[tr], Y[tr]
    sig = [r.sigma[tg] for tg in r.system.targets]
    P = {k: truth["consts"][k] for k in r.system.params}
    starts = truth["starts"]
    y_at0 = np.array([starts[_state_key(s[0])] for s in r.system.states], float)
    t_first = float(Xt[:, 0].min())
    if t_first > t[0]:
        y_at0 = ns["simulate"](P, y_at0, float(t[0]), np.array([t_first]))[:, 0]
    cost_truth = ns["cost_at"](Xt, Yt, sig, P, y_at0)
    cost_oracle = ns["fit_from"](Xt, Yt, sig, P, y_at0)
    n_res = Yt.size
    p = len(r.system.params) + len(r.system.states)
    s2 = 2 * cost_oracle / (n_res - p)
    low = st["cost_lowest"]
    stat = 2 * (low - cost_oracle) / s2
    rec.update(cost_lowest=low, cost_oracle=cost_oracle, cost_truth=cost_truth, s2=s2,
               stat=stat, b3=bool(stat <= 3.84), truth_check=bool(low <= cost_truth + 0.5 * s2),
               returned_is_lowest=st["returned_is_lowest"], ef_secs=round(ef.seconds, 1))
    return rec


RIGHT = ["S1", "S2", "S3", "S4", "S5", "S6"]
WRONG = ["W1", "W2", "W3", "W4", "W5", "W6"]


def plan(block):
    """The stage 3 runs (PLAN.md, stage 3): (key, case, seed, n, pct, split, models)."""
    out = []
    if block == "A":
        for n, pct in [(150, 0.01), (50, 0.05)]:
            for case in RIGHT + WRONG:
                for seed in md.SEEDS_VAL:
                    out.append((f"A/{case}/{seed}/{n}/{pct}", case, seed, n, pct, "random", "all"))
    elif block == "B":
        for case in RIGHT + WRONG:
            for seed in md.SEEDS_VAL:
                out.append((f"B/forecast/{case}/{seed}", case, seed, 150, 0.01, "forecast", "all"))
        for case in RIGHT:
            for seed in md.SEEDS_COV:
                out.append((f"B/cov/{case}/{seed}", case, seed, 150, 0.01, "random", ["equation_fit"]))
        for seed in md.SEEDS_COV_U:
            out.append((f"B/U/S1/{seed}", "S1", seed, 150, {"R": 0.01, "F": 0.05}, "random",
                        ["equation_fit"]))
    else:
        raise ValueError("block is A or B")
    return out


def _line(rec):
    b3 = "-" if rec.get("b3") is None else f"stat {rec['stat']:.2f} {'PASS' if rec['b3'] else 'FAIL'}"
    h = rec["held_out"]
    hh = f"ratio {h['ratio']:.2f}{' WARN' if h['warned'] else ''}" if h["ran"] else "held-out not run"
    sh = " ".join(f"{tg}:{v['p']:.3g}{'!' if v['warned'] else ''}" for tg, v in rec["shape"].items() if v["ran"])
    lo = " ".join(f"{tg}:{v['p']:.3g}{'!' if v['warned'] else ''}" for tg, v in rec["local"].items() if v["ran"])
    return (f"{rec['case']} {rec['seed']} n{rec['n']} {rec['pct']} {rec['split']}: {b3} | {hh} | "
            f"shape {sh} | alone {lo} | named {rec['named']} | best {rec['best']} | {rec['secs']}s")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "validate":
        if STAGE < 3:
            sys.exit("validation runs only at stage 3: set STAGE = 3 in this file first")
        block = sys.argv[2]
        dest = HERE / "validation" / f"block_{block}.jsonl"
        dest.parent.mkdir(exist_ok=True)
        done = set()
        if dest.exists():
            for line in dest.read_text(encoding="utf-8").splitlines():
                d = json.loads(line)
                done.add(d["key"])
        for key, case, seed, n, pct, split, models in plan(block):
            if key in done:
                continue
            try:
                rec = run(case, seed, n, pct, split, models)
                rec["finished"] = bool(rec.get("consts")) and all(
                    np.isfinite(v) for v, _ in rec["consts"].values())
                rec["error"] = None
            except Exception as exc:              # B1 counts it; the run goes on
                rec = dict(case=case, seed=seed, n=n, pct=pct, split=split, finished=False,
                           error=f"{type(exc).__name__}: {exc}")
            rec["key"] = key
            with open(dest, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=float) + "\n")
            print(key, "ERROR " + rec["error"] if rec.get("error") else _line(rec), flush=True)
    elif mode == "dev":
        models = sys.argv[2].split(",") if len(sys.argv) > 2 else "all"
        dest = HERE / "dev" / "harness_dev.jsonl"
        dest.parent.mkdir(exist_ok=True)
        for case in ["S1", "S2", "S3", "S4", "S5", "W1", "W2", "W3", "W4", "W5"]:
            for seed in md.SEEDS_DEV:
                rec = run(case, seed, models=models)
                with open(dest, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, default=float) + "\n")
                print(_line(rec), flush=True)
    else:
        case, seed, n, pct = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
        split = sys.argv[6] if len(sys.argv) > 6 else "random"
        models = sys.argv[7].split(",") if len(sys.argv) > 7 else "all"
        rec = run(case, seed, n, pct, split, models)
        print(_line(rec))
        print(json.dumps(rec, default=float, indent=1))
