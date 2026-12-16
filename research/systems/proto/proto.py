"""Stage 1 prototype for research/systems/PLAN.md: the joint classical fit of a typed ODE
system, outside the package, and the oracle fit for bar B3 / kill rule K0.

Development seeds only (9101-9103). Not the package's code; nothing here is graded except
K0 (B3's rule on S1-S5 at 150 points and 1%).

    python proto.py S1 9101            # one run, prints a JSON record
    python proto.py all                # S1-S5 x dev seeds, appends to k0.jsonl
"""
import platform

platform._wmi_query = lambda *a, **k: (_ for _ in ()).throw(OSError())   # WMI hang guard
import json
import re
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.interpolate import make_smoothing_spline
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import make_data as md   # noqa: E402

N_GUESS, N_FULL, MAX_NFEV = 128, 6, 200


# ---------- the typed system ----------

def parse(eqs: list[str], measured: list[str], known: dict):
    """Each equation solved for its target's highest derivative (PLAN.md target rule)."""
    names = set()
    rows = []
    for text in eqs:
        t = re.sub(r"([A-Za-z]\w*)('+)", lambda m: f"{m.group(1)}__{len(m.group(2))}", text)
        t = t.replace("^", "**")
        lhs, rhs = t.split("=")
        ids = set(re.findall(r"[A-Za-z]\w*", t))
        names |= ids
        loc = {i: sp.Symbol(i) for i in ids}
        rows.append((sp.sympify(lhs, locals=loc) - sp.sympify(rhs, locals=loc), ids))
    order_in = []
    for expr, ids in rows:
        orders = {}
        for i in ids:
            m = re.fullmatch(r"(\w+?)__(\d+)", i)
            base, k = (m.group(1), int(m.group(2))) if m else (i, 0)
            if base in measured:
                orders[base] = max(orders.get(base, 0), k)
        top = max(orders.values())
        tg = [b for b, k in orders.items() if k == top]
        if len(tg) != 1:
            raise ValueError(f"cannot tell the target of {expr}")
        order_in.append((tg[0], top))
    targets = [t for t, _ in order_in]
    order = dict(order_in)
    states = [f"{t}__{k}" if k else t for t in targets for k in range(order[t])]
    hi = {t: sp.Symbol(f"{t}__{order[t]}") for t in targets}
    exprs = {}
    for (expr, _), t in zip(rows, targets):
        sol = sp.solve(expr, hi[t])
        if len(sol) != 1:
            raise ValueError(f"cannot solve for {hi[t]}")
        exprs[t] = sol[0].subs({sp.Symbol(k): v for k, v in known.items()})
    used = set().union(*[e.free_symbols for e in exprs.values()])
    consts = sorted(str(s) for s in used if str(s) not in states)
    S = [sp.Symbol(s) for s in states]
    C = [sp.Symbol(c) for c in consts]
    f_hi = sp.lambdify(S + C, [exprs[t] for t in targets], "numpy")
    return dict(targets=targets, order=order, states=states, consts=consts, f_hi=f_hi)


def rhs_fn(sysd, c):
    st, targets, order = sysd["states"], sysd["targets"], sysd["order"]
    nxt = []   # for each state, index of its derivative state, or -1 for a highest derivative
    for s in st:
        m = re.fullmatch(r"(\w+?)__(\d+)", s)
        base, k = (m.group(1), int(m.group(2))) if m else (s, 0)
        nxt.append(st.index(f"{base}__{k + 1}") if k + 1 < order[base] else -1)
    hi_pos = [targets.index(re.sub(r"__\d+$", "", s)) for s in st]

    def f(t, y):
        h = sysd["f_hi"](*y, *c)
        return [y[j] if j >= 0 else h[hi_pos[i]] for i, j in enumerate(nxt)]
    return f


class _TooCostly(Exception):
    pass


MAX_WORK = 20000   # right-hand-side calls per solve, as the package's MAX_WORK idea


def simulate(sysd, c, y0, t0, ts, limit=np.inf):
    """States at the sorted times ts (all >= t0); None if the solve fails, a state runs past
    `limit` (a runaway guess), or the solve needs more than MAX_WORK calls (as the package's
    single-equation fit does)."""
    f = rhs_fn(sysd, c)
    calls = [0]
    budget = max(MAX_WORK, 50 * len(ts))

    def g(t, y):
        calls[0] += 1
        if calls[0] > budget:
            raise _TooCostly
        return f(t, y)

    def runaway(t, y):
        return limit - float(np.max(np.abs(y)))

    runaway.terminal = True
    scale = float(np.max(np.abs(y0))) or 1.0
    try:
        with np.errstate(all="ignore"):
            sol = solve_ivp(g, (t0, ts[-1]), y0, t_eval=ts, method="LSODA", rtol=1e-8,
                            atol=1e-10 * scale, events=runaway)
    except Exception:
        return None
    if not sol.success or sol.status == 1 or sol.y.shape[1] != len(ts) \
            or not np.all(np.isfinite(sol.y)):
        return None
    return sol.y


# ---------- noise level (round 1, fourth-order differences, all rows) ----------

def noise_diff4(y):
    w = np.array([(-1) ** j * comb(4, j) for j in range(5)], float)
    w /= np.sqrt(np.sum(w ** 2))
    return float(np.sqrt(np.mean(np.convolve(y, w, mode="valid") ** 2)))


# ---------- the fit ----------

def fit(sysd, t, Y, sig, rng):
    """Joint least squares on the training points. Y: dict target -> values (sorted t)."""
    targets, st, cn = sysd["targets"], sysd["states"], sysd["consts"]
    tpos = [st.index(tg) for tg in targets]
    t0 = t[0]
    yv = np.concatenate([Y[tg] / sig[tg] for tg in targets])
    nc = len(cn)

    big = 100 * max(float(np.max(np.abs(Y[tg]))) for tg in targets)

    def resid(theta):
        out = simulate(sysd, theta[:nc], theta[nc:], t0, t, limit=big)
        if out is None:
            return np.full(len(yv), 1e3)
        r = np.concatenate([out[p] / sig[tg] for p, tg in zip(tpos, targets)]) - yv
        return np.clip(r, -1e3, 1e3)

    def cost(theta):
        r = resid(theta)
        return 0.5 * float(r @ r)

    # smoothing splines through each target: start values and gradient matching
    spl = {tg: make_smoothing_spline(t, Y[tg]) for tg in targets}
    y0_spl = []
    for s in st:
        m = re.fullmatch(r"(\w+?)__(\d+)", s)
        base, k = (m.group(1), int(m.group(2))) if m else (s, 0)
        y0_spl.append(float(spl[base].derivative(k)(t0)) if k else float(spl[base](t0)))
    y0_spl = np.array(y0_spl)
    y0_raw = y0_spl.copy()
    for tg in targets:                      # option 2: the first data value itself
        y0_raw[st.index(tg)] = Y[tg][0]
    # option 3 (chosen on development seeds, S2 at 50 points and 5%): a start whose sign
    # disagrees with nearly all of its column (a smoothed infected count of -37 when the
    # true start is 5) is replaced by 1% of the column's largest value, same sign as the data
    y0_pos = y0_spl.copy()
    for tg in targets:
        yy, i = Y[tg], st.index(tg)
        for sgn in (1, -1):
            if np.mean(sgn * yy > 0) >= 0.9 and sgn * y0_spl[i] <= 0:
                y0_pos[i] = 0.01 * sgn * float(np.max(sgn * yy))
    options = [y0_spl, y0_raw] + ([y0_pos] if not np.array_equal(y0_pos, y0_spl) else [])

    lo, hi = np.quantile(t, [0.1, 0.9])
    tg_grid = t[(t >= lo) & (t <= hi)]
    S_grid = []
    for s in st:
        m = re.fullmatch(r"(\w+?)__(\d+)", s)
        base, k = (m.group(1), int(m.group(2))) if m else (s, 0)
        S_grid.append(spl[base].derivative(k)(tg_grid) if k else spl[base](tg_grid))
    D_grid = [spl[tg].derivative(sysd["order"][tg])(tg_grid) for tg in targets]
    dscale = [np.std(d) + 1e-12 for d in D_grid]

    def gm_resid(c):
        h = sysd["f_hi"](*S_grid, *c)
        return np.concatenate([(np.broadcast_to(hj, d.shape) - d) / s
                               for hj, d, s in zip(h, D_grid, dscale)])

    gm_best = None
    for g in [np.ones(nc)] + [rng.choice([-1, 1], nc) * 10 ** rng.uniform(-2, 1, nc)
                              for _ in range(20)]:
        try:
            r = least_squares(gm_resid, g, max_nfev=200)
        except Exception:
            continue
        if np.all(np.isfinite(r.x)) and (gm_best is None or r.cost < gm_best.cost):
            gm_best = r
    gm = gm_best.x if gm_best is not None else np.ones(nc)
    sign = np.where(gm < 0, -1.0, 1.0)

    # screen: gradient-matching start plus random guesses with its signs, two start options
    cands = [np.concatenate([gm, o]) for o in options]
    n_fixed = len(cands)
    for _ in range(N_GUESS):
        c = sign * 10 ** rng.uniform(-2, 2, nc)
        cands.append(np.concatenate([c, options[rng.integers(len(options))]]))
    scored = sorted(((cost(th), i) for i, th in enumerate(cands)), key=lambda z: z[0])
    picks, seen = [], []
    for cst, i in scored:
        key = tuple(np.round(np.log10(np.abs(cands[i][:nc]) + 1e-300) * 2))
        if i < n_fixed or key not in seen:
            picks.append(i)
            seen.append(key)
        if len(picks) >= N_FULL + 2:
            break
    fits = []
    for i in dict.fromkeys(list(range(n_fixed)) + picks):
        try:
            r = least_squares(resid, cands[i], x_scale="jac", max_nfev=MAX_NFEV)
            fits.append(r)
        except Exception:
            continue
    best = min(fits, key=lambda r: r.cost)
    return dict(best=best, resid=resid, cost=cost, gm=gm, n_fits=len(fits),
                screen_best=float(scored[0][0]))


def run(case: str, seed: int, n: int = 150, pct: float = 0.01, holdout: float = 0.2):
    c = md.CASES[case]
    data, truth, sigma = md.make(case, seed, n, pct)
    sysd = parse(md.typed(case), c["measured"], c["known"])
    rng_split = np.random.default_rng(seed)
    perm = rng_split.permutation(n)
    n_test = max(1, int(round(holdout * n)))
    train = np.sort(perm[n_test:])
    t = data["t"][train]
    Y = {tg: data[tg][train] for tg in sysd["targets"]}
    sig = {tg: noise_diff4(data[tg]) for tg in sysd["targets"]}     # all rows, before the split
    t_start = time.time()
    out = fit(sysd, t, Y, sig, np.random.default_rng([seed, 3]))
    secs = time.time() - t_start
    best, resid, cost = out["best"], out["resid"], out["cost"]
    nc = len(sysd["consts"])

    # oracle: true constants and true states at the first training time
    c_true = np.array([truth["consts"][k] for k in sysd["consts"]])
    y_true0 = np.array([truth["starts"][s.replace("__1", "'")] for s in sysd["states"]])
    if t[0] > data["t"][0]:
        y_true0 = simulate(sysd, c_true, y_true0, data["t"][0], np.array([data["t"][0], t[0]]))[:, -1]
    th_true = np.concatenate([c_true, y_true0])
    cost_truth = cost(th_true)
    oracle = least_squares(resid, th_true, x_scale="jac", max_nfev=MAX_NFEV)
    n_res = len(t) * len(sysd["targets"])
    p = len(th_true)
    s2 = 2 * oracle.cost / (n_res - p)
    stat = 2 * (best.cost - oracle.cost) / s2
    return dict(case=case, seed=seed, n=n, pct=pct, secs=round(secs, 1),
                consts=sysd["consts"], fit=[float(v) for v in best.x[:nc]],
                truth=[float(v) for v in c_true],
                cost_lowest=float(best.cost), cost_oracle=float(oracle.cost),
                cost_truth=float(cost_truth), s2=float(s2), stat=float(stat),
                b3_pass=bool(stat <= 3.84),
                truth_check=bool(best.cost <= cost_truth + 0.5 * s2),
                noise_ratio={tg: sig[tg] / sigma[tg] for tg in sysd["targets"]},
                gm=[float(v) for v in out["gm"]], n_fits=out["n_fits"])


if __name__ == "__main__":
    if sys.argv[1] == "all":
        dest = HERE / "k0.jsonl"
        for case in ["S1", "S2", "S3", "S4", "S5"]:
            for seed in md.SEEDS_DEV:
                rec = run(case, seed)
                with open(dest, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(case, seed, f"stat {rec['stat']:.2f}", "PASS" if rec["b3_pass"] else "FAIL",
                      f"{rec['secs']}s", flush=True)
    else:
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 150
        pct = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
        print(json.dumps(run(sys.argv[1], int(sys.argv[2]), n, pct), indent=1))
