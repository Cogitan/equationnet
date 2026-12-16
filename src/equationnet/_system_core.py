# ---- classical fit of a system of ODEs (equationnet) --------------------------------
# This text is copied into every saved system script after the lines that define
# TARGETS, ORDER, STATE_INFO, PARAMS, PARAMS_OF, RULES and HIGHEST for your equations.
# It is never imported on its own.
#
# The fit: every target and its derivatives below its order form the state; the
# constants and the state at the first training time are fitted by least squares, each
# target's misfit divided by its noise level. Starts: constants fitted to the slopes of
# smoothed curves (gradient matching), then 128 random guesses with the same signs,
# scored with one solve each; the best few get a full fit. Among fits that tie within the
# noise, the smoothest is kept. Then each target's noise level is re-estimated from its
# own leftover error and the fit is redone once with those weights; the standard errors
# use them.
from scipy.integrate import solve_ivp
from scipy.interpolate import make_smoothing_spline
from scipy.optimize import least_squares

N_GUESS = 128      # random starting guesses, each scored with one solve
N_FULL = 6         # of those, how many different ones get a full fit
MAX_NFEV = 200     # function evaluations per full fit
MAX_WORK = 20000   # right-hand-side calls allowed per solve (a runaway guess stops early)
DIFF_STEP = 1e-4   # relative step for finite-difference slopes: above the solver's own error
                   # (rtol 1e-8), which makes SciPy's default step stop fits early


def _const(name, z):
    """Constant `name` from its unrestricted fit number z (RULES: signs and ranges)."""
    r = RULES.get(name)
    if r is None:
        return z
    z = np.clip(z, -700.0, 700.0)
    if r == ">0":
        return np.exp(z)
    if r == "<0":
        return -np.exp(z)
    lo, hi = r
    return lo + (hi - lo) / (1.0 + np.exp(-z))


def _raw(name, c):
    """Fit number for constant value c (inverse of _const); a value that breaks the rule
    is moved inside it."""
    r = RULES.get(name)
    if r is None:
        return float(c)
    if r in (">0", "<0"):
        a = abs(float(c))
        return float(np.log(a)) if np.isfinite(a) and a > 0 else float(np.log(1e-3))
    lo, hi = r
    f = (float(c) - lo) / (hi - lo)
    f = min(max(f, 1e-3), 1 - 1e-3) if np.isfinite(f) else 0.5
    return float(np.log(f / (1 - f)))


def _slope(name, z):
    """d(constant)/d(fit number), to carry standard errors over to the constant."""
    r = RULES.get(name)
    if r is None:
        return 1.0
    z = float(np.clip(z, -700.0, 700.0))
    if r in (">0", "<0"):
        return float(np.exp(z))
    lo, hi = r
    e = 1.0 / (1.0 + np.exp(-z))
    return float((hi - lo) * e * (1 - e))


class _TooCostly(Exception):
    pass


def _active_states(active):
    """Indices into STATE_INFO of the states of the active targets."""
    return [i for i, (_, tg, _) in enumerate(STATE_INFO) if tg in active]


def _solver(P, active, inputs):
    """Right-hand side over the active targets' states; other targets come from inputs
    (callables of time), as measured quantities."""
    idx = _active_states(active)
    names = [STATE_INFO[i][0] for i in idx]
    nxt, hip = [], []
    for i in idx:
        name, tg, k = STATE_INFO[i]
        if k + 1 < ORDER[tg]:
            nxt.append(names.index(tg + "_" + "t" * (k + 1)))
            hip.append(-1)
        else:
            nxt.append(-1)
            hip.append(TARGETS.index(tg))

    def f(t, y):
        V = dict(zip(names, y))
        for name, fn in inputs.items():
            V[name] = fn(t)
        out = []
        for j, h in zip(nxt, hip):
            out.append(y[j] if j >= 0 else HIGHEST[h](t, V, P))
        return out
    return f, idx


def simulate(P, y0, t0, ts, active=None, inputs=None, limit=np.inf, partial=False):
    """States (rows: the active targets' states) at times ts, solved from the state y0 at
    t0 forwards and backwards. None if the solver fails, runs past `limit`, or needs
    more than MAX_WORK evaluations; with partial=True, NaN only at the times it did not
    reach instead (a failed backward solve leaves the forward times alone)."""
    active = TARGETS if active is None else active
    f, idx = _solver(P, active, inputs or {})
    ts = np.asarray(ts, float)
    out = np.empty((len(idx), len(ts)))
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
    for mask in (ts >= t0, ts < t0):
        if not mask.any():
            continue
        tt = np.unique(ts[mask])
        forward = tt[0] >= t0
        end = tt.max() if forward else tt.min()
        if end == t0:
            out[:, mask] = np.asarray(y0, float)[:, None]
            continue
        try:
            with np.errstate(all="ignore"):
                sol = solve_ivp(g, (t0, end), y0, t_eval=tt if forward else tt[::-1],
                                method="LSODA", rtol=1e-8, atol=1e-10 * scale, events=runaway)
        except Exception:
            sol = None
        # solve_ivp leaves y as an empty list when it fails before the first requested time
        y = None if sol is None else np.asarray(sol.y, float).reshape(len(idx), -1)
        whole = sol is not None and sol.success and sol.status != 1 \
            and y.shape[1] == len(tt) and np.all(np.isfinite(y))
        if not whole and not partial:
            return None
        vals = np.full((len(idx), len(tt)), np.nan)
        if sol is not None:
            got = y[:, :len(tt)]
            good = np.all(np.isfinite(got), axis=0)
            reach = len(good) if good.all() else int(np.argmin(good))
            if forward:
                vals[:, :reach] = got[:, :reach]
            else:
                vals[:, len(tt) - reach:] = got[:, :reach][:, ::-1]
        pos = np.searchsorted(tt, ts[mask])
        out[:, mask] = vals[:, pos]
    return out


def noise_level(y):
    """Noise standard deviation from fourth-order differences of neighboring points
    (evenly spaced data; no model): research/only-real-answers/round1, Q0."""
    w = np.array([1.0, -4.0, 6.0, -4.0, 1.0]) / np.sqrt(70.0)
    return float(np.sqrt(np.mean(np.convolve(y, w, mode="valid") ** 2)))


def _fit(t, Y, sigma, active, inputs, rng, keep_search=False):
    """Least-squares fit of the active targets' equations on times t (sorted). Y: target ->
    values; sigma: target -> noise level. Returns a dict with the best fit and the pieces
    the standard errors and checks need."""
    idx = _active_states(active)
    pn = [p for p in PARAMS if any(p in PARAMS_OF[TARGETS.index(tg)] for tg in active)]
    nc = len(pn)
    t0 = float(t[0])
    yv = np.concatenate([np.asarray(Y[tg], float) / sigma[tg] for tg in active])
    rows = [[STATE_INFO[i][0] for i in idx].index(tg) for tg in active]
    big = 100 * max(float(np.max(np.abs(Y[tg]))) for tg in active)

    def consts(z):
        return {p: float(_const(p, z[i])) for i, p in enumerate(pn)}

    def resid(theta, w=sigma):
        out = simulate(consts(theta[:nc]), theta[nc:], t0, t, active, inputs, limit=big)
        y = np.concatenate([np.asarray(Y[tg], float) / w[tg] for tg in active])
        if out is None:
            return np.full(len(y), 1e3)
        r = np.concatenate([out[k] / w[tg] for k, tg in zip(rows, active)]) - y
        return np.clip(r, -1e3, 1e3)

    def cost(theta):
        r = resid(theta)
        return 0.5 * float(r @ r)

    spl = {tg: make_smoothing_spline(t, Y[tg]) for tg in active}

    def spline_state(i, at):
        _, tg, k = STATE_INFO[i]
        return spl[tg].derivative(k)(at) if k else spl[tg](at)

    y0_spl = np.array([float(spline_state(i, t0)) for i in idx])
    y0_raw = y0_spl.copy()
    for k, tg in zip(rows, active):            # the first data value itself
        y0_raw[k] = float(Y[tg][0])
    # a start whose sign disagrees with nearly all of its column (a smoothed count of -37
    # where the true start is 5) is replaced by 1% of the column's largest value
    y0_pos = y0_spl.copy()
    for k, tg in zip(rows, active):
        yy = np.asarray(Y[tg], float)
        for sgn in (1, -1):
            if np.mean(sgn * yy > 0) >= 0.9 and sgn * y0_spl[k] <= 0:
                y0_pos[k] = 0.01 * sgn * float(np.max(sgn * yy))
    options = [y0_spl, y0_raw] + ([y0_pos] if not np.array_equal(y0_pos, y0_spl) else [])

    # gradient matching: constants fitted to the smoothed curves' slopes
    lo, hi = np.quantile(t, [0.1, 0.9])
    tg_grid = t[(t >= lo) & (t <= hi)]
    if len(tg_grid) < 5:
        tg_grid = t
    V = {STATE_INFO[i][0]: spline_state(i, tg_grid) for i in idx}
    for name, fn in inputs.items():
        V[name] = np.array([fn(x) for x in tg_grid])
    D = [spl[tg].derivative(ORDER[tg])(tg_grid) for tg in active]
    ds = [float(np.std(d)) or 1.0 for d in D]

    def gm_resid(c):
        P = dict(zip(pn, c))
        return np.concatenate([(np.broadcast_to(np.asarray(HIGHEST[TARGETS.index(tg)](tg_grid, V, P), float),
                                                d.shape) - d) / s for tg, d, s in zip(active, D, ds)])

    gm = None
    for g in [np.ones(nc)] + [rng.choice([-1.0, 1.0], nc) * 10 ** rng.uniform(-2, 1, nc)
                              for _ in range(20)]:
        try:
            with np.errstate(all="ignore"):
                r = least_squares(gm_resid, g, max_nfev=200)
        except Exception:
            continue
        if np.all(np.isfinite(r.x)) and np.isfinite(r.cost) and (gm is None or r.cost < gm.cost):
            gm = r
    gm_c = gm.x if gm is not None else np.ones(nc)
    gm_z = np.array([_raw(p, c) for p, c in zip(pn, gm_c)])
    sign = np.where(gm_c < 0, -1.0, 1.0)

    cands = [np.concatenate([gm_z, o]) for o in options]
    n_fixed = len(cands)
    for _ in range(N_GUESS):
        c = sign * 10 ** rng.uniform(-2, 2, nc)
        z = np.array([_raw(p, v) for p, v in zip(pn, c)])
        cands.append(np.concatenate([z, options[rng.integers(len(options))]]))
    scored = sorted(((cost(th), i) for i, th in enumerate(cands)), key=lambda q: q[0])
    picks, seen = [], []
    for _, i in scored:
        key = tuple(np.round(np.log10(np.abs(cands[i][:nc]) + 1e-300) * 2))
        if i < n_fixed or key not in seen:
            picks.append(i)
            seen.append(key)
        if len(picks) >= N_FULL + n_fixed:
            break
    fits = []
    for i in dict.fromkeys(list(range(n_fixed)) + picks):
        try:
            fits.append(least_squares(resid, cands[i], x_scale="jac", max_nfev=MAX_NFEV, diff_step=DIFF_STEP))
        except Exception:
            continue
    if not fits:
        raise RuntimeError("no starting guess converged")
    low = min(f.cost for f in fits)
    lowest = min(fits, key=lambda f: f.cost)
    # fits that tie within the noise: keep the smoothest (fewest turning points)
    noise = 2 * low / max(1, len(yv) - len(fits[0].x))
    dense = np.linspace(t.min(), t.max(), 20 * len(t))

    def turns(theta):
        sim = simulate(consts(theta[:nc]), theta[nc:], t0, dense, active, inputs, limit=big)
        if sim is None:
            return np.inf
        return int(sum(np.sum(np.diff(np.sign(np.diff(sim[k]))) != 0) for k in rows))

    tied = [f for f in fits if 2 * (f.cost - low) <= 4 * noise]
    best = min(tied, key=lambda f: (turns(f.x), f.cost))
    out = {"best": best, "pn": pn, "t0": t0, "idx": idx, "consts": consts, "resid": resid,
           "cost_lowest": float(low), "cost_best": float(best.cost), "n_fits": len(fits),
           "lowest": lowest}
    return out


def train(X, Y, seed=0, sigma=None):
    """Fit the system to times X[:, 0] and targets Y (one column per target, TARGETS
    order). sigma: noise level per target (default: estimated from the data)."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    o = np.argsort(X[:, 0], kind="stable")
    t, Yo = X[o, 0], Y[o]
    if sigma is None:
        sigma = [noise_level(Yo[:, j]) if len(t) >= 50 else float(np.std(Yo[:, j]))
                 for j in range(len(TARGETS))]
    sig = {tg: (float(s) if s > 0 else 1e-12) for tg, s in zip(TARGETS, sigma)}
    Yd = {tg: Yo[:, j] for j, tg in enumerate(TARGETS)}
    rng = np.random.default_rng([seed, 7])
    f = _fit(t, Yd, sig, TARGETS, {}, rng)
    best, pn, nc = f["best"], f["pn"], len(f["pn"])
    # re-estimate each target's noise from its own leftover error (degrees of freedom split
    # by rows), refit once with those weights; the standard errors use them
    r = best.fun
    n = len(t)
    dof = max(1.0, n - len(best.x) / len(TARGETS))
    sig2 = {}
    for j, tg in enumerate(TARGETS):
        rj = r[j * n:(j + 1) * n]
        sig2[tg] = sig[tg] * float(np.sqrt(np.sum(rj ** 2) / dof)) or sig[tg]
    try:
        refit = least_squares(lambda th: f["resid"](th, sig2), best.x, x_scale="jac", max_nfev=MAX_NFEV, diff_step=DIFF_STEP)
        theta = refit.x
        J = refit.jac
    except Exception:
        theta, J = best.x, best.jac
    try:
        cov = np.linalg.pinv(J.T @ J)
        se_raw = np.sqrt(np.clip(np.diag(cov), 0, None))
        cond = np.linalg.cond(J.T @ J)
        if not np.isfinite(cond) or cond > 1e14:
            se_raw = np.where(se_raw > 0, se_raw, np.inf)
    except Exception:
        se_raw = np.full(len(theta), np.inf)
    P = f["consts"](theta[:nc])
    se = {p: float(se_raw[i] * abs(_slope(p, theta[i]))) for i, p in enumerate(pn)}
    return {"P": P, "se": se, "t0": f["t0"], "y0": [float(v) for v in theta[nc:]],
            "sigma": [sig[tg] for tg in TARGETS], "sigma_refit": [sig2[tg] for tg in TARGETS],
            "cost_lowest": f["cost_lowest"], "cost_returned": f["cost_best"],
            "returned_is_lowest": bool(f["best"] is f["lowest"]), "n_fits": f["n_fits"]}


def predict(state, X):
    """Every target at times X[:, 0]: one column per target, TARGETS order. NaN at times
    the equations cannot be solved to (often times before the first training time: some
    equations settle forwards and blow up backwards); the other times are unaffected."""
    t = np.asarray(X, float).reshape(len(X), -1)[:, 0]
    out = simulate(state["P"], state["y0"], state["t0"], t, partial=True)
    rows = [[STATE_INFO[i][0] for i in _active_states(TARGETS)].index(tg) for tg in TARGETS]
    return out[rows].T


def fitted_params(state):
    return dict(state["P"])


def uncertainty(state):
    return dict(state["se"])


def cost_at(X, Y, sigma, P, y0):
    """0.5 * sum of squared misfits divided by sigma, at constants P and start y0 (at the
    first time in X), with no fitting: for checking a fit against known values."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    o = np.argsort(X[:, 0], kind="stable")
    t = X[o, 0]
    sim = simulate(dict(P), y0, float(t[0]), t)
    if sim is None:
        return float("inf")
    rows = [[STATE_INFO[i][0] for i in _active_states(TARGETS)].index(tg) for tg in TARGETS]
    r = np.concatenate([(sim[k] - Y[o, j]) / sigma[j] for j, k in enumerate(rows)])
    return 0.5 * float(r @ r)


def fit_from(X, Y, sigma, P, y0):
    """A local least-squares fit started at constants P and start y0, same weights:
    the oracle in research/systems/PLAN.md (bar B3). Returns its cost."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    o = np.argsort(X[:, 0], kind="stable")
    t = X[o, 0]
    pn = [p for p in PARAMS]
    nc = len(pn)
    big = 100 * float(np.max(np.abs(Y)))
    rows = [[STATE_INFO[i][0] for i in _active_states(TARGETS)].index(tg) for tg in TARGETS]

    def resid(theta):
        c = {p: float(_const(p, theta[i])) for i, p in enumerate(pn)}
        sim = simulate(c, theta[nc:], float(t[0]), t, limit=big)
        if sim is None:
            return np.full(Y.size, 1e3)
        return np.clip(np.concatenate([(sim[k] - Y[o, j]) / sigma[j] for j, k in enumerate(rows)]),
                       -1e3, 1e3)
    th = np.concatenate([[_raw(p, P[p]) for p in pn], np.asarray(y0, float)])
    return float(least_squares(resid, th, x_scale="jac", max_nfev=MAX_NFEV, diff_step=DIFF_STEP).cost)


def solo(X, Y, target, sigma, seed=0):
    """Fit one target's equation alone, the other targets entering as measured inputs
    (smoothing splines through their data): the localization check. Returns a function
    of time giving that target's fitted curve."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    o = np.argsort(X[:, 0], kind="stable")
    t, Yo = X[o, 0], Y[o]
    j = TARGETS.index(target)
    inputs = {}
    for k, tg in enumerate(TARGETS):
        if tg != target:
            s = make_smoothing_spline(t, Yo[:, k])
            inputs[tg] = (lambda sp_: (lambda x: float(sp_(x))))(s)
    sig = {target: float(sigma[j]) or 1e-12}
    f = _fit(t, {target: Yo[:, j]}, sig, [target], inputs, np.random.default_rng([seed, 11]))
    best, nc = f["best"], len(f["pn"])
    P = f["consts"](best.x[:nc])
    y0 = best.x[nc:]
    row = [STATE_INFO[i][0] for i in _active_states([target])].index(target)

    def curve(ts):
        sim = simulate(P, y0, f["t0"], np.asarray(ts, float), [target], inputs, partial=True)
        return sim[row]
    return curve
