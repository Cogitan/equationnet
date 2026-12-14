"""Round 2: two "no real answer fits" tests that need no noise level.

R  residual ratio. The classical fit (equation_fit only, holdout 0.02, as round 1)
   gives residuals res on all n points. R = mean(res^2) / (0.5 * mean(diff(res)^2)),
   the von Neumann ratio inverted: about 1 when the residuals are white noise,
   larger when they carry a smooth misfit (a wrong equation). Null by permuting
   the residuals (B = 9999, fixed generator): shuffling keeps their size and
   destroys their order, so no noise level is used. Fitted residuals of a right
   equation are slightly negatively correlated (cov = -sigma^2 H), which makes the
   test conservative, not liberal.

U  universal inference (Wasserman, Ramdas & Balakrishnan 2020), split likelihood
   ratio with sigma free. D0 = even-indexed points, D1 = odd. Null: the equation
   fitted on D0 (the one point fit() holds out of D0 is dropped from D0 entirely),
   Gaussian likelihood maximised over sigma: -m/2 (log(2 pi RSS0/m) + 1).
   Alternative: a cubic smoothing spline fitted on D1 (scipy GCV), sigma = RMS of
   its leave-one-out errors on D1 (a predictive spread, D1 only); its Gaussian log
   density on D0. (Dev check: sigma from the order-4 difference estimator on 25
   points gave log T of -9 to -13 on seed 1997, so the LOO spread was chosen on dev.)
   Warn when log T >= log(1/ALPHA). Valid in finite samples if the fit finds the
   least-squares optimum on D0.

Also recorded (not barred): round 1's estimated-noise F statistic on the full fit,
to check the full fit reproduces round 1's records.

    python r2.py out.jsonl --n 150 --noise 0.01 --seeds 1997,1998,1999
"""
import platform


def _no_wmi(*a, **k):
    raise OSError("wmi disabled")


platform._wmi_query = _no_wmi

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from math import comb  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.interpolate import make_smoothing_spline  # noqa: E402

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "bench/incomplete"))
from validate import make, truth  # noqa: E402  same cases and generator as rounds 1.2.0 and 1

ALPHA = 0.01
B = 9999
HOLDOUT = 0.02
CASES = ["T1", "T3", "N1", "T4", "T5", "T6"]
WRONG = ["T1", "T3", "T4", "T5", "T6"]


def diff_weights(m):
    w = np.array([(-1) ** j * comb(m, j) for j in range(m + 1)], float)
    return w / np.sqrt(np.sum(w ** 2))


def noise_sd(y, m=4):
    """Model-free noise SD (round 1's Q0 estimator) and its effective degrees of freedom."""
    w = diff_weights(m)
    e = np.convolve(y, w, mode="valid")
    rho = [np.sum(w[:len(w) - k] * w[k:]) for k in range(1, m + 1)]
    nu = len(e) / (1 + 2 * np.sum(np.square(rho)))
    return float(np.sqrt(np.mean(e ** 2))), float(nu)


def ratio(res):
    return float(np.mean(res ** 2) / (0.5 * np.mean(np.diff(res) ** 2)))


def ratio_test(res, seed=12345):
    r = ratio(res)
    rng = np.random.default_rng(seed)
    perms = np.array([rng.permutation(res) for _ in range(B)])
    den = 0.5 * np.mean(np.diff(perms, axis=1) ** 2, axis=1)
    rb = np.mean(res ** 2) / den
    return r, float((1 + np.sum(rb >= r)) / (B + 1))


def loo_sd(t1, u1):
    """Predictive SD of the D1 smoothing spline: RMS of its leave-one-out errors on D1
    (each refit chooses its own GCV smoothing). Uses D1 only."""
    e = []
    for j in range(len(t1)):
        k = np.arange(len(t1)) != j
        e.append(u1[j] - make_smoothing_spline(t1[k], u1[k])(t1[j]))
    return float(np.sqrt(np.mean(np.square(e))))


def held_out(n):
    """Indices fit() holds out with split='random', holdout=HOLDOUT, seed=0 (fit.py _split)."""
    n_out = max(1, int(round(HOLDOUT * n)))
    return np.random.default_rng(0).permutation(n)[:n_out]


def eqfit(t, u, eq):
    import equationnet as en
    with contextlib.redirect_stdout(io.StringIO()):
        r = en.fit(eq, {"t": t, "u": u}, models=["equation_fit"], split="random", holdout=HOLDOUT,
                   verbose=False)
    return r.candidates["equation_fit"]


def check(t, u, eq):
    n = len(u)
    rec = {}
    c = eqfit(t, u, eq)
    if not c.ok:
        return dict(status=c.status)
    res = u - np.asarray(c.predict(t)).ravel()
    p = len(c.params) + (2 if "''" in eq else 1)
    sd, nu = noise_sd(u)
    F = (np.sum(res ** 2) / (n - p)) / sd ** 2
    R, pR = ratio_test(res)
    rec.update(status="ok", p=p, params=c.params, rms=float(np.sqrt(np.mean(res ** 2))), sd_hat=sd,
               nu=round(nu, 1), F=float(F), pF=float(stats.f.sf(F, n - p, nu)), R=R, pR=pR,
               warnR=bool(pR < ALPHA))
    # U: split likelihood ratio
    i0, i1 = np.arange(0, n, 2), np.arange(1, n, 2)
    t0, u0, t1, u1 = t[i0], u[i0], t[i1], u[i1]
    c0 = eqfit(t0, u0, eq)
    if not c0.ok:
        rec.update(statusU=c0.status, warnU=False)
        return rec
    keep = np.ones(len(i0), bool)
    keep[held_out(len(i0))] = False
    r0 = (u0 - np.asarray(c0.predict(t0)).ravel())[keep]
    m = int(keep.sum())
    rss0 = float(np.sum(r0 ** 2))
    ll_null = -m / 2 * (np.log(2 * np.pi * rss0 / m) + 1)
    spl = make_smoothing_spline(t1, u1)
    s1 = loo_sd(t1, u1)
    ll_alt = float(np.sum(stats.norm.logpdf(u0[keep] - spl(t0[keep]), 0, s1)))
    logT = float(ll_alt - ll_null)
    rec.update(statusU="ok", logT=logT, warnU=bool(logT >= np.log(1 / ALPHA)), sd_alt=s1,
               rms0=float(np.sqrt(rss0 / m)))
    return rec


def make_ar(case, seed, n, noise, rho):
    """Same signal; noise is AR(1) with lag-1 correlation rho, same marginal SD."""
    t, u_clean = make(case, seed, n, 0.0)
    z = np.random.default_rng(seed).standard_normal(n)
    e = np.empty(n)
    e[0] = z[0]
    for i in range(1, n):
        e[i] = rho * e[i - 1] + np.sqrt(1 - rho ** 2) * z[i]
    return t, u_clean + noise * (u_clean.max() - u_clean.min()) * e


def run(out, n, noise, seeds, rho=0.0, right_only=False):
    jobs = [(c, "correct", truth(c)[4]) for c in CASES]
    if not right_only:
        jobs += [(c, "incomplete", truth(c)[3]) for c in WRONG]
    with open(out, "a", encoding="utf-8") as fh:
        for case, kind, eq in jobs:
            for seed in seeds:
                t, u = make(case, seed, n, noise) if rho == 0 else make_ar(case, seed, n, noise, rho)
                _, u_clean = make(case, seed, n, 0.0)
                t_start = time.time()
                rec = dict(case=case, kind=kind, equation=eq, seed=seed, n=n, noise=noise, rho=rho,
                           sd_true=noise * (u_clean.max() - u_clean.min()), **check(t, u, eq))
                rec["seconds"] = round(time.time() - t_start, 1)
                print(case, kind, seed, f"R={rec.get('R', float('nan')):.3f} pR={rec.get('pR', float('nan')):.4f}",
                      f"logT={rec.get('logT', float('nan')):.2f}", rec.get("warnR"), rec.get("warnU"),
                      rec["seconds"], "s", flush=True)
                fh.write(json.dumps(rec, default=str) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--seeds", default="1997,1998,1999")
    ap.add_argument("--rho", type=float, default=0.0)
    ap.add_argument("--right-only", action="store_true")
    a = ap.parse_args()
    run(a.out, a.n, a.noise, [int(s) for s in a.seeds.split(",")], a.rho, a.right_only)
