"""Data generator for research/systems/PLAN.md. Committed with the bars, before any
validation seed is run.

Every case: an even time grid, noiseless curves from scipy's LSODA (rtol 1e-10, atol 1e-12),
then independent Gaussian noise per measured column with sigma = pct * (max - min of that
column's noiseless curve).

Seed streams (PLAN.md item 16 of the review): truths are jittered from
default_rng([seed, 2, k]); noise comes from default_rng([seed, 1, k]), k = the case's
position in CASES (amendment A1, 2026-12-14, before any validation seed: without k every
case drew the same streams); the seed passed to en.fit is the plain seed. Jitter: every fitted constant and every nonzero start value is
multiplied by exp(U(-0.2, 0.2)); known constants (N) and zero starts are not jittered.

S6 and W6 are held out: before the validation run, only `python make_data.py --ranges`
may simulate them (noiseless curves, to check ranges); no fit of any kind runs on them.
"""
import platform

platform._wmi_query = lambda *a, **k: (_ for _ in ()).throw(OSError())   # WMI hang guard
import sys

import numpy as np
from scipy.integrate import solve_ivp

JITTER = 0.2
SEEDS_DEV = [9101, 9102, 9103]
SEEDS_VAL = [9201, 9202, 9203]
SEEDS_COV = list(range(9300, 9320))      # B2, B1, B3: 150 points, 1%
SEEDS_COV_U = list(range(9320, 9340))    # condition U: S1 with unequal relative noise
CONDITIONS = {"150_1pct": (150, 0.01), "50_5pct": (50, 0.05)}

# Each case: typed system (as the user would type it), measured targets, the true right-hand
# sides (first-order state form), state names, constants (truth), known constants, starts,
# time range. For second-order targets the state holds the target and its first derivative.

def _s1(p, s):
    R, F = s
    return [p["a"] * R - p["b"] * R * F, p["c"] * R * F - p["d"] * F]


def _w1(p, s):
    R, F = s
    return [p["a"] * R * (1 - R / p["K"]) - p["b"] * R * F, p["c"] * R * F - p["d"] * F]


def _s2(p, s):
    S, I, Rc = s
    inf = p["beta"] * S * I / p["N"]
    return [-inf, inf - p["gamma"] * I, p["gamma"] * I]


def _w2(p, s):
    S, E, I, Rc = s
    inf = p["beta"] * S * I / p["N"]
    return [-inf, inf - p["sigma"] * E, p["sigma"] * E - p["gamma"] * I, p["gamma"] * I]


def _s3(p, s, cubic=0.0):
    x1, v1, x2, v2 = s
    a1 = -p["c"] * v1 - p["k"] * x1 - p["g"] * (x1 - x2) - cubic * x1 ** 3
    a2 = -p["c"] * v2 - p["k"] * x2 - p["g"] * (x2 - x1)
    return [v1, a1, v2, a2]


def _w3(p, s):
    return _s3(p, s, cubic=p["h"])


def _s4(p, s):
    A, B = s
    return [-p["k1"] * A, p["k1"] * A - p["k2"] * B]


def _w4(p, s):
    A, B = s
    r = p["V"] * A / (p["Km"] + A)
    return [-r, r - p["k2"] * B]


def _s5(p, s):
    v, w = s
    return [v - v ** 3 / 3 - w + p["Iext"], p["e"] * (v + p["a"] - p["b"] * w)]


def _s6(p, s, h=0.0):
    x, y, z = s
    return [p["a"] * x + p["b"] * y,
            p["c"] * x + p["d"] * y + p["e"] * z,
            p["f"] * y + p["g"] * z - h * z ** 2]


def _w6(p, s):
    return _s6(p, s, h=p["h"])


CASES = {
    # right systems
    "S1": dict(typed=["R' = a*R - b*R*F", "F' = c*R*F - d*F"], rhs=_s1,
               states=["R", "F"], measured=["R", "F"],
               consts=dict(a=1.0, b=0.1, c=0.075, d=1.5), known={},
               starts=dict(R=10.0, F=5.0), t=(0.0, 15.0)),
    "S2": dict(typed=["S' = -beta*S*I/N", "I' = beta*S*I/N - gamma*I", "Rc' = gamma*I"], rhs=_s2,
               states=["S", "I", "Rc"], measured=["S", "I", "Rc"],
               consts=dict(beta=0.5, gamma=0.1), known=dict(N=1000.0),
               starts=dict(S=995.0, I=5.0, Rc=0.0), t=(0.0, 60.0)),
    "S3": dict(typed=["x1'' + c*x1' + k*x1 + g*(x1 - x2) = 0",
                      "x2'' + c*x2' + k*x2 + g*(x2 - x1) = 0"], rhs=_s3,
               states=["x1", "x1'", "x2", "x2'"], measured=["x1", "x2"],
               consts=dict(c=0.1, k=1.0, g=0.2), known={},
               starts={"x1": 1.0, "x1'": 0.0, "x2": 0.0, "x2'": 0.0}, t=(0.0, 40.0)),
    "S4": dict(typed=["A' = -k1*A", "B' = k1*A - k2*B"], rhs=_s4,
               states=["A", "B"], measured=["A", "B"],
               consts=dict(k1=0.5, k2=0.15), known={},
               starts=dict(A=10.0, B=0.0), t=(0.0, 30.0)),
    "S5": dict(typed=["v' = v - v^3/3 - w + Iext", "w' = e*(v + a - b*w)"], rhs=_s5,
               states=["v", "w"], measured=["v", "w"],
               consts=dict(Iext=0.5, e=0.08, a=0.7, b=0.8), known={},
               starts=dict(v=-1.0, w=1.0), t=(0.0, 100.0)),
    # held out until validation: three equations, constants of both signs, written with +
    "S6": dict(typed=["x' = a*x + b*y", "y' = c*x + d*y + e*z", "z' = f*y + g*z"], rhs=_s6,
               states=["x", "y", "z"], measured=["x", "y", "z"],
               consts=dict(a=-0.4, b=0.3, c=0.2, d=-0.5, e=0.25, f=0.3, g=-0.2), known={},
               starts=dict(x=5.0, y=0.0, z=1.0), t=(0.0, 20.0)),
    # incomplete systems: data from a richer truth, typed as the matching S case
    "W1": dict(typed="S1", rhs=_w1, states=["R", "F"], measured=["R", "F"],
               consts=dict(a=1.0, b=0.1, c=0.075, d=1.5, K=30.0), known={},
               starts=dict(R=10.0, F=5.0), t=(0.0, 15.0), names=["R"]),
    "W2": dict(typed="S2", rhs=_w2, states=["S", "E", "I", "Rc"], measured=["S", "I", "Rc"],
               consts=dict(beta=0.5, sigma=0.3, gamma=0.1), known=dict(N=1000.0),
               starts=dict(S=995.0, E=0.0, I=5.0, Rc=0.0), t=(0.0, 60.0), names=["I"]),
    "W3": dict(typed="S3", rhs=_w3, states=["x1", "x1'", "x2", "x2'"], measured=["x1", "x2"],
               consts=dict(c=0.1, k=1.0, g=0.2, h=0.5), known={},
               starts={"x1": 1.0, "x1'": 0.0, "x2": 0.0, "x2'": 0.0}, t=(0.0, 40.0),
               names=["x1"]),
    "W4": dict(typed="S4", rhs=_w4, states=["A", "B"], measured=["A", "B"],
               consts=dict(V=1.0, Km=2.0, k2=0.15), known={},
               starts=dict(A=10.0, B=0.0), t=(0.0, 30.0), names=["A", "B"]),
    "W5": dict(typed=["v' = q*v - w + Iext", "w' = e*(v + a - b*w)"], rhs=_s5,
               states=["v", "w"], measured=["v", "w"],
               consts=dict(Iext=0.5, e=0.08, a=0.7, b=0.8), known={},
               starts=dict(v=-1.0, w=1.0), t=(0.0, 100.0), names=["v"]),
    "W6": dict(typed="S6", rhs=_w6, states=["x", "y", "z"], measured=["x", "y", "z"],
               consts=dict(a=-0.4, b=0.3, c=0.2, d=-0.5, e=0.25, f=0.3, g=-0.2, h=0.3), known={},
               starts=dict(x=5.0, y=0.0, z=1.0), t=(0.0, 20.0), names=["z"]),
}
HELD_OUT = {"S6", "W6"}


def typed(case: str) -> list[str]:
    t = CASES[case]["typed"]
    return CASES[t]["typed"] if isinstance(t, str) else t


def truth(case: str, seed: int) -> tuple[dict, dict]:
    """Jittered constants and starts for this seed."""
    c = CASES[case]
    rng = np.random.default_rng([seed, 2, list(CASES).index(case)])     # amendment A1
    consts = {k: v * float(np.exp(rng.uniform(-JITTER, JITTER))) for k, v in c["consts"].items()}
    starts = {k: (v * float(np.exp(rng.uniform(-JITTER, JITTER))) if v != 0 else 0.0)
              for k, v in c["starts"].items()}
    return consts, starts


def curves(case: str, consts: dict, starts: dict, n: int):
    c = CASES[case]
    p = dict(consts, **c["known"])
    t = np.linspace(*c["t"], n)
    sol = solve_ivp(lambda tt, s: c["rhs"](p, s), c["t"], [starts[k] for k in c["states"]],
                    t_eval=t, method="LSODA", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(f"{case}: {sol.message}")
    return t, {k: sol.y[i] for i, k in enumerate(c["states"]) if k in c["measured"]}


def make(case: str, seed: int, n: int, pct, held_out_ok: bool = False):
    """One dataset: dict of columns (t plus the measured targets), the truth, and the noise
    sigma per column. pct is one number, or a dict per measured column (condition U)."""
    if case in HELD_OUT and not held_out_ok:
        raise RuntimeError(f"{case} is held out until the validation run (PLAN.md)")
    consts, starts = truth(case, seed)
    t, clean = curves(case, consts, starts, n)
    rng = np.random.default_rng([seed, 1, list(CASES).index(case)])     # amendment A1
    data, sigma = {"t": t}, {}
    for k in CASES[case]["measured"]:
        frac = pct[k] if isinstance(pct, dict) else pct
        sigma[k] = frac * float(np.ptp(clean[k]))
        data[k] = clean[k] + sigma[k] * rng.standard_normal(n)
    return data, dict(consts=consts, starts=starts, known=CASES[case]["known"]), sigma


if __name__ == "__main__" and "--ranges" in sys.argv:
    # noiseless ranges only, nominal truths: allowed for every case, including held-out ones
    for case, c in CASES.items():
        t, clean = curves(case, c["consts"], c["starts"], 400)
        print(case, ", ".join(f"{k} {v.min():.4g}..{v.max():.4g}" for k, v in clean.items()))
