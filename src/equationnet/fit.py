"""fit(): build every model for an equation, train each, rank them on held-out data."""

from __future__ import annotations

import copy
import csv
import inspect
import re
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .models import MODELS, NotApplicable, render, check_rules
from .parse import Equation, check_name, parse_equation


@dataclass(frozen=True)
class YourModel:
    """Your own model, scored on the same held-out points as the built-in ones.

    model         : anything with fit(X, y) and predict(X) that copy.deepcopy can copy (a
                    scikit-learn estimator, your own class), or a plain function predict(X) that needs no
                    training. X has one column per variable, in the data's column order
                    (target left out); y is the target. A fresh copy is trained for every
                    held-out split, so the object you pass is never changed.
    name          : a short name for the table (default: the class or function name;
                    your_model_N, by position, for a lambda or a callable with no name).
    uses_equation : whether the model uses the equation. False (default) treats it as a
                    data-only model. Either way, when it ties with a built-in model the
                    built-in one is returned: equationnet cannot see how much your model
                    is constrained.

    Optional methods on the model: fitted_params() -> {name: value} and
    uncertainty() -> {name: standard error}, shown in the table like the built-in models'.
    """
    model: object
    name: str | None = None
    uses_equation: bool = False


def custom(model, name: str | None = None, uses_equation: bool = False) -> YourModel:
    """Wrap your own model to name it or say that it uses the equation; see YourModel."""
    return YourModel(model, name, uses_equation)


@dataclass
class Candidate:
    name: str
    title: str
    uses_equation: bool
    script: str | None = field(default=None, repr=False)
    status: str = "ok"                 # "ok", "not applicable: ...", "failed: ..."
    holdout_rmse: float = float("nan")   # mean over folds when cross-validated
    train_rmse: float = float("nan")
    fold_rmse: list = field(default_factory=list)
    fold_errors: list = field(default_factory=list, repr=False)   # held-out residuals per fold
    params: dict = field(default_factory=dict)
    param_se: dict = field(default_factory=dict)    # standard errors, where the model gives them
    seconds: float = 0.0
    namespace: dict | None = field(default=None, repr=False)
    state: object = field(default=None, repr=False)
    yours: bool = False                # a model passed in by the user (YourModel)
    yardstick: bool = False            # shown and scored, never returned (see YARDSTICKS)
    variables: tuple = ()              # the data's variable columns, in order
    aliases: dict = field(default_factory=dict, repr=False)   # {equation name: your data's column name}
    domain: tuple | None = field(default=None, repr=False)    # (low, high) per variable of the training data

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def holdout_errors(self) -> np.ndarray | None:
        """Residuals on every held-out point, all folds together."""
        return np.concatenate(self.fold_errors) if self.fold_errors else None

    @property
    def note(self) -> str | None:
        """A warning the model attached to its fit (for example, another answer fits the
        data equally well), or None."""
        return self.state.get("note") if isinstance(self.state, dict) else None

    def predict(self, X) -> np.ndarray:
        """Predictions at X: one row per point, one column per variable (in the data's
        column order). With one variable, a single number or a flat list also works,
        e.g. predict([12, 14]) or predict(12.0). Named input (a DataFrame, a dict of
        columns, or a pandas Series for one point) is matched by name, not position."""
        d = len(self.variables)
        series = hasattr(X, "index") and hasattr(X, "to_dict") and not hasattr(X, "columns")
        names = {v: [v] + ([self.aliases[v]] if v in self.aliases else []) for v in self.variables}
        if series and d == 1 and not any(n in X.index for n in names[self.variables[0]]):
            X = np.asarray(X, float)                # a Series of values (e.g. df.t): one point each
            series = False
        named = hasattr(X, "columns") or isinstance(X, dict) or series
        if named and d:
            keys = list(X.columns) if hasattr(X, "columns") else list(X.keys() if isinstance(X, dict) else X.index)
            pick = {v: next((n for n in names[v] if n in keys), None) for v in self.variables}
            missing = [v for v, k in pick.items() if k is None]
            if missing:
                want = ", ".join(" or ".join(names[v]) for v in self.variables)
                raise ValueError(f"predict input has no column {', '.join(missing)} (it needs {want})")
            if hasattr(X, "columns") or isinstance(X, dict):
                X = np.column_stack([np.atleast_1d(np.asarray(X[pick[v]], float)) for v in self.variables])
            else:                                   # a Series with variable names: one point
                X = np.asarray([[float(X[pick[v]]) for v in self.variables]])
        a = np.asarray(X, float)
        if a.ndim > 2:
            raise ValueError(f"predict needs a 2-D input (one row per point); got {a.ndim} dimensions")
        if a.ndim < 2:
            if d == 1:
                a = a.reshape(-1, 1)
            elif d and a.ndim == 1 and a.size == d:
                a = a.reshape(1, -1)
            else:
                raise ValueError(f"predict needs one row per point with {d} columns "
                                 f"({', '.join(self.variables)}), e.g. [[1.0, 0.5], [2.0, 0.5]]")
        elif d and a.shape[1] != d:
            raise ValueError(f"predict needs {d} column(s) ({', '.join(self.variables)}); "
                             f"got {a.shape[1]}")
        bad = ~np.all(np.isfinite(a), axis=1) if a.ndim == 2 and len(a) else None
        if bad is not None and bad.any():
            out = np.full(len(a), np.nan)
            if (~bad).any():
                out[~bad] = self.predict(a[~bad])
            return out
        if not self.uses_equation and self.domain is not None and len(a):
            lo, hi = self.domain
            span = np.where(hi > lo, hi - lo, 1.0)
            out = np.any((a < lo - 0.05 * span) | (a > hi + 0.05 * span), axis=1)
            if out.any():
                import warnings
                warnings.warn(f"{self.title} does not use the equation, and {int(out.sum())} of the "
                              f"{len(a)} points are outside the range of the data it was trained on; "
                              "its predictions there are guesses (a model that uses the equation "
                              "extrapolates far better)", stacklevel=2)
        return self.namespace["predict"](self.state, a)

    def learned_function(self, name: str, z) -> np.ndarray:
        if "learned_function" not in (self.namespace or {}):
            raise ValueError(f"{self.title} has no learned functions")
        return self.namespace["learned_function"](self.state, name, z)

    def save(self, path) -> Path:
        path = Path(path)
        path.write_text(self.script, encoding="utf-8")
        return path


# Tie rule. When several models are within the noise of the lowest held-out error,
# the held-out data cannot say which is better, so the one the equation constrains most
# is returned: the more the equation constrains a model, the less it can fit noise.
# Order: the classical fit (a few constants), the physics polynomial (tens of
# coefficients, held by the equation), the PINN (thousands of weights, held by the
# equation), then the data-only models.
SIMPLEST_FIRST = ["equation_fit", "poly_physics", "pinn", "poly", "spline", "nn"]

# Only real answers (research/only-real-answers, P1, amendment A1): the PINN and the physics
# polynomial hold the equation only as a training penalty, so their curves need not solve
# it. Where the classical fit, whose curve is the solver's own solution, applies (one
# variable, no unknown function), they are yardsticks: scored and shown, never returned,
# never used for constant warnings. They still count in the "equation may be incomplete"
# check, where a curve that bends away from the equation and fits better is evidence.
# Validated on fresh seeds: research/only-real-answers/p1/RESULTS-P1.md.
YARDSTICKS = ("pinn", "poly_physics")


def _with_se(name, value, se):
    if se is None:
        return f"{name}={value:.4g}"
    if not np.isfinite(se):
        return f"{name}={value:.4g} (+-inf)"
    return f"{name}={value:.4g}+-{se:.2g}"


def _simplicity(c: "Candidate"):
    """Tie order: the built-in models in SIMPLEST_FIRST order, then yours (those that
    use the equation first). How much your model is constrained is unknown, so a tie
    never resolves to it while a built-in model is tied."""
    if not c.yours and c.name in SIMPLEST_FIRST:
        return (SIMPLEST_FIRST.index(c.name), 0)
    return (len(SIMPLEST_FIRST), 0 if c.uses_equation else 1)


def _noise_bound(e: np.ndarray) -> float:
    """Upper confidence bound on the noise standard deviation from n held-out residuals:
    rms * sqrt(n / chi2_0.025(n)), 97.5% for zero-mean normal residuals of one model chosen
    beforehand (somewhat less for the lowest of several models). If the model behind them
    is not at the noise, the true noise is lower still."""
    from scipy.stats import chi2
    n = len(e)
    return float(np.sqrt(np.mean(e ** 2)) * np.sqrt(n / chi2.ppf(0.025, n)))


INCOMPLETE_RATIO = 1.5      # equation_notes: classical fit's held-out error (the table's) vs the lowest
INCOMPLETE_MIN_POINTS = 3   # equation_notes: fewest held-out points it judges on

# Leftover-shape check (research/only-real-answers/round2): needs no noise level. The
# classical fit's residuals on all the data, in order of the variable, are compared with
# their own point-to-point jumps: R = mean(res^2) / (0.5 * mean(diff(res)^2)) is about 1
# when they are independent noise and larger when they roll smoothly (a missing term).
# Null: the same residuals shuffled (keeps their size, destroys their order). Bars frozen
# before this check ran on any seed (PREREG-R2.md, cb6735c); RESULTS-R2.md: 0/108 right
# equations flagged, 74/90 wrong ones caught (the 1.5x line on seeds 3001-3003: 18/30
# datasets). It cannot tell a missing term from noise correlated point to point (lag-1
# 0.2, 150 points: 2 of 3 noise draws flagged all six right equations), so the note says so.
SHAPE_ALPHA = 0.01
SHAPE_MIN_POINTS = 50          # validated at 50 and 150 points
SHAPE_PERMUTATIONS = 9999
SHAPE_SEED = 12345             # fixed, so the same data always give the same p
SHAPE_BUDGET = 5e7             # permutations x points; fewer permutations past it (at least 999)


def residual_ratio(res, permutations: int = SHAPE_PERMUTATIONS, seed: int = SHAPE_SEED):
    """(R, p) for residuals in order. R = mean(res^2) / (0.5 * mean(diff(res)^2)): about 1
    for independent noise, larger when neighboring residuals are alike. p: share of
    shuffled orders (plus the observed one) with R at least as large."""
    res = np.asarray(res, float)
    num = float(np.mean(res ** 2))
    r = num / (0.5 * float(np.mean(np.diff(res) ** 2)))
    rng = np.random.default_rng(seed)
    chunk = max(1, int(5e5 // len(res)))     # about 4 MB of shuffles at a time
    hits, done = 0, 0
    while done < permutations:
        b = min(chunk, permutations - done)
        perms = np.array([rng.permutation(res) for _ in range(b)])
        rb = num / (0.5 * np.mean(np.diff(perms, axis=1) ** 2, axis=1))
        hits += int(np.sum(rb >= r))
        done += b
    return float(r), float((1 + hits) / (permutations + 1))


def _shape_check(cand: "Candidate", X: np.ndarray, y: np.ndarray, var: str) -> dict:
    """The leftover-shape check on the classical fit (see SHAPE_ALPHA), or why it was not run."""
    n = len(y)
    if n < SHAPE_MIN_POINTS:
        return {"status": f"not run: {n} points; it needs at least {SHAPE_MIN_POINTS}"}
    t = X[:, 0]
    order = np.argsort(t, kind="stable")
    if np.any(np.diff(t[order]) == 0):
        return {"status": f"not run: some values of {var} repeat, so the next point in {var} "
                          "is not defined"}
    try:
        res = (y - np.asarray(cand.predict(X), float).ravel())[order]
    except Exception as exc:
        return {"status": f"not run: the classical fit could not predict every point ({exc})"}
    if not np.all(np.isfinite(res)):
        return {"status": "not run: the classical fit predicts NaN or infinite values at some points"}
    if not np.any(np.diff(res)):
        return {"status": "not run: the classical fit passes through every point"}
    b = SHAPE_PERMUTATIONS if n * SHAPE_PERMUTATIONS <= SHAPE_BUDGET else max(999, int(SHAPE_BUDGET // n))
    r, p = residual_ratio(res, b)
    return {"status": "ok", "ratio": r, "p": p, "n": n, "var": var, "permutations": b}

TIE_SE = 2.0   # how many standard errors of the best model's held-out MSE count as a tie


def _within_noise(c: "Candidate", top: "Candidate") -> bool:
    """Two-standard-error rule: c ties with top when its mean squared held-out error is
    within TIE_SE standard errors of top's (the standard error of top's own MSE).

    Measured against the best model's own spread, not the paired difference: a paired
    test can call a model with one exploding prediction "tied" (its huge error inflates
    the spread it is judged by), and can leave out a close model while tying a worse one.
    Chosen in the stage F review (TESTPLAN.md) over the paired one-standard-error rule."""
    a, b = c.holdout_errors, top.holdout_errors
    if a is None or b is None or len(a) != len(b) or len(a) < 2:
        return False
    se = float(np.std(b ** 2, ddof=1) / np.sqrt(len(b)))
    return float(np.mean(a ** 2)) <= float(np.mean(b ** 2)) + TIE_SE * se


NOISE_QUANTILE = 0.975   # a model is also tied when its held-out MSE is below this quantile
                         # of what pure measurement noise gives on that many points


def _noise_floor(candidates, n: int, cap: float | None = None) -> float | None:
    """Largest held-out MSE that pure measurement noise reaches on n points (97.5% of the
    time), or None. The noise level is the smallest training error of the data-only
    models (they assume no equation, so a wrong equation cannot raise it; a training
    error is at or below the noise, so this errs toward fewer ties).

    Why: with a few held-out points, a data-only model can score well below the noise
    by luck while a model that is right to within the noise scores at the noise, and
    the standard-error test cannot see that both are at the noise floor.

    cap: an RMS error the noise level may not exceed (Result.tied always passes one).
    When the built-in data-only models all underfit, their training error is their
    misfit, not the noise, and without a cap models far worse than the lowest would tie
    with it. A built-in model gets the generous cap, an upper confidence bound on the
    noise from the lowest model's held-out residuals (_noise_bound), because on a few
    held-out points a model can score well below the noise by luck; a model of yours
    gets the strict cap, the lowest model's held-out RMS error itself. Both lean toward
    returning a built-in model. Since 1.1 the generous cap also applies when a built-in
    model is lowest (TESTPLAN.md, "1.1"); before, that case had no cap."""
    from scipy.stats import chi2
    # built-in data-only models only: a model of yours that nearly interpolates the
    # training points would pull the estimate toward zero
    s = [c.train_rmse for c in candidates
         if c.ok and not c.uses_equation and not c.yours and np.isfinite(c.train_rmse)]
    if not s or n < 1:
        return None
    level = min(s) if cap is None else min(min(s), cap)
    return float(chi2.ppf(NOISE_QUANTILE, n) / n * level ** 2)


@dataclass
class Result:
    equation: Equation
    split: str
    n_train: int                       # points the returned models were trained on
    n_holdout: int                     # points scored per fold (or in the single split)
    candidates: dict[str, Candidate]
    folds: int = 1                     # 1 = one held-out split; >1 = cross-validation
    pick: str = "simplest"             # "simplest" (tie rule) or "lowest" (lowest error)
    dropped: list = field(default_factory=list)   # data rows left out (missing or non-finite values)
    notes: list = field(default_factory=list)     # other things the result must say
    shape: dict | None = None                     # leftover-shape check (_shape_check), or None
    _data: tuple | None = field(default=None, repr=False)   # (X, y) the fit used, for residuals()

    @property
    def ranked(self) -> list[Candidate]:
        ok = [c for c in self.candidates.values() if c.ok and np.isfinite(c.holdout_rmse)]
        return sorted(ok, key=lambda c: c.holdout_rmse)

    @property
    def answers(self) -> list[Candidate]:
        """Ranked models that can be returned: all but the yardsticks."""
        return [c for c in self.ranked if not c.yardstick]

    @property
    def tied(self) -> list[Candidate]:
        """Answers within the noise of the lowest answer's held-out error (lowest first):
        within two standard errors of it, or at the measurement-noise floor (_noise_floor).
        Yardsticks are left out (see YARDSTICKS)."""
        return self._tied_in(self.answers)

    def _tied_in(self, r: list[Candidate]) -> list[Candidate]:
        if not r:
            return []
        e = r[0].holdout_errors
        if e is None:
            return r[:1] + [c for c in r[1:] if _within_noise(c, r[0])]
        cands, n = self.candidates.values(), len(e)
        # Leans toward the built-in models both ways (README, "Your own model"):
        strict = _noise_floor(cands, n, float(np.sqrt(np.mean(e ** 2))))   # yours vs the lowest
        generous = _noise_floor(cands, n, _noise_bound(e))                 # built-ins vs the lowest

        def at_floor(c):
            f = strict if c.yours else generous
            return f is not None and c.holdout_errors is not None and \
                float(np.mean(c.holdout_errors ** 2)) <= f
        return r[:1] + [c for c in r[1:] if _within_noise(c, r[0]) or at_floor(c)]

    @property
    def best(self) -> Candidate:
        """pick="simplest": the simplest model among those tied with the lowest error.
        pick="lowest": the lowest error."""
        if not self.ranked:
            raise RuntimeError("no model finished; see result.table()")
        if not self.answers:
            raise RuntimeError("only yardsticks finished (the PINN and the physics polynomial, whose "
                               "curves need not solve the equation, are never returned); include "
                               "the classical fit or a data-only model")
        if self.pick == "lowest":
            return self.answers[0]
        return min(self.tied, key=_simplicity)

    def __getitem__(self, name: str) -> Candidate:
        return self.candidates[name]

    def _constant_checks(self):
        """Per constant: (data-based problems, model disagreement or None, classical value,
        classical standard error)."""
        # yours are left out: their constants need not mean the equation's (a 'c' in
        # exp(-c*t) is half the c in u_tt + c*u_t + k*u = 0)
        good = [c for c in self.tied if c.uses_equation and c.params and not c.yours]
        ref = self.candidates.get("equation_fit")
        out = {}
        for p in self.equation.params:
            pool = good + ([ref] if ref is not None and ref.ok and ref not in good else [])
            vals = {c.title: c.params[p] for c in pool if p in c.params and np.isfinite(c.params[p])}
            se = ref.param_se.get(p) if ref is not None and ref.ok else None
            v = ref.params.get(p) if ref is not None and ref.ok else None
            parts = []
            edge = ref is not None and ref.ok and isinstance(ref.state, dict) and p in ref.state.get("edge", ())
            if edge:
                parts.append(f"at the end of the range you stated, so its standard error is "
                             f"undefined there; widen or drop the range for {p} to see where the "
                             "data put it")
            elif se is not None and not np.isfinite(se):
                parts.append(f"not determined (the classical fit is as good along a whole "
                             f"range of {p})")
            elif se is not None and v is not None and abs(v) <= 2 * se:
                parts.append(f"consistent with 0 (classical fit {v:.4g} +- {se:.2g}): the data "
                             "cannot tell it from zero")
            elif se is not None and v is not None and se > 0.5 * abs(v):
                parts.append(f"poorly determined (classical fit {v:.4g} +- {se:.2g})")
            elif ref is not None and ref.ok and isinstance(ref.state, dict) and p in ref.state.get("loose", ()):
                parts.append(f"poorly determined: set to half or one and a half times its value "
                             f"({v:.4g}), the classical fit refits the data as well")
            spread = None
            if len(vals) > 1:
                lo, hi = min(vals.values()), max(vals.values())
                big = hi - lo > 0.1 * max(abs(lo), abs(hi))
                if se is not None and np.isfinite(se):
                    big = big and hi - lo > 2 * se
                if big:
                    spread = (lo, hi)
            out[p] = (parts, spread, v, se)
        return out

    def constant_notes(self) -> list[str]:
        """Plain-language warnings about constants the data do not pin down.

        Judged from the classical fit's standard error: infinite, more than half the
        value, or the value within 2 standard errors of zero; or from its profile check
        (the classical ODE fit refits the data as well with the constant moved by half). Disagreement between the
        equation models is added here only when there is no such standard error, or the
        constant is already flagged; otherwise it is a separate note
        (disagreement_notes), because a pinned-down classical fit and a looser PINN can
        disagree while the data do determine the constant."""
        notes = []
        for p, (parts, spread, v, se) in self._constant_checks().items():
            if spread and (parts or se is None or not np.isfinite(se)):
                parts = parts + [f"the equation models disagree, {spread[0]:.4g} to {spread[1]:.4g}"]
            if parts and parts[0].startswith("at the end of the range"):
                notes.append(f"{p}: " + "; ".join(parts) + ".")
            elif parts:
                notes.append(f"{p}: " + "; ".join(parts) + ". If you know it, pass known={'" + p +
                             "': ...}. Otherwise more or longer data may help, unless only a "
                             "combination of constants is determined.")
        return notes

    def disagreement_notes(self) -> list[str]:
        """Constants the classical fit pins down (small standard error) but on which the
        equation models the held-out data cannot tell apart give clearly different values
        (more than 10% and more than 2 standard errors apart)."""
        notes = []
        for p, (parts, spread, v, se) in self._constant_checks().items():
            if spread and not parts and se is not None and np.isfinite(se):
                notes.append(f"{p}: the equation models give {spread[0]:.4g} to {spread[1]:.4g}, "
                             f"while the classical fit gives {v:.4g} +- {se:.2g}. The data pin {p} "
                             "down if the classical fit is right; the models' predictions are "
                             "equally good on the held-out points, so compare them on your data "
                             "before trusting one value.")
        return notes

    def equation_notes(self) -> list[str]:
        """A warning when the held-out data say the equation, as written, misses something.

        The classical fit follows the equation exactly, so when the equation is right no
        other model should beat it by more than the noise. When it finished but is not
        within the noise of the lowest held-out error (not in Result.tied), something
        else explains the held-out data better: the equation leaves something out, or
        the classical fit did not find its best constants.

        Stricter than the tie rule, because a warning claims more than a pick: the
        classical fit's held-out error (the table's number) must also be at least
        INCOMPLETE_RATIO times the lowest, with at least INCOMPLETE_MIN_POINTS held-out
        points scored. Set on the benchmark and real-data records: with an exactly right
        equation the tie rule alone left the classical fit out in 2 of 12 synthetic runs,
        at 1.10x and 1.20x; the known-wrong runs it left out were 1.65x to 12.6x (the other
        known-wrong runs were tied). Validation: TESTPLAN.md, "1.2.0".

        Silent when the classical fit is the lowest or within this margin, which is
        also what too little data looks like: a missing term can be there and still be
        within the noise, so silence is not a clean bill of health.

        Also the leftover-shape warning (shape_notes), which needs no noise level."""
        return self._held_out_notes() + self.shape_notes()

    def shape_notes(self) -> list[str]:
        """A warning when the classical fit's leftover error has a shape that independent
        noise does not (the leftover-shape check, SHAPE_ALPHA). Needs no noise level."""
        s = self.shape
        if not s or s.get("status") != "ok" or s["p"] >= SHAPE_ALPHA:
            return []
        v = s["var"]
        return [f"the classical fit's leftover error (data minus its curve, in order of {v}) has "
                f"a shape that independent noise does not: residual ratio {s['ratio']:.3g} (about 1 "
                f"for noise), p = {s['p']:.2g}. This check needs no noise level. Either the equation "
                "leaves something out, or the classical fit did not find its best constants, or "
                "the measurement noise is correlated from one point to the next (filtering, "
                "oversampling or slow drift make neighboring noise values alike, and this check "
                f"cannot tell that from a missing term). To look: plot result.residuals() (the "
                f"leftover against {v}); a smooth trend is a missing term, a fine ripple is likely "
                "correlated noise."]

    def _held_out_notes(self) -> list[str]:
        ref = self.candidates.get("equation_fit")
        r = self.ranked              # yardsticks included: a looser curve that fits better is evidence
        if ref is None or not ref.ok or not r or ref is r[0] or ref in self._tied_in(r):
            return []
        low = r[0]
        scored = ref.holdout_errors
        if scored is not None and len(scored) < INCOMPLETE_MIN_POINTS:
            return []
        # the numbers the table shows (with cv > 1, the mean over folds), so the warning
        # and the table agree
        if ref.holdout_rmse < INCOMPLETE_RATIO * low.holdout_rmse:
            return []
        head = (f"the classical fit, which follows the equation exactly, has held-out error "
                f"{ref.holdout_rmse:.4g}; {low.title} has {low.holdout_rmse:.4g}, lower by more "
                "than the noise. ")
        if low.yardstick:
            head += (f"({low.title} holds the equation only as a training penalty, so its curve can "
                     "bend away from it; here bending away fits better.) ")
        if self.equation.ufuncs:
            names = ", ".join(sorted({u.name for u in self.equation.ufuncs}))
            return [head + f"The classical fit takes {names} to be a cubic, which may be too "
                    f"simple a shape (compare the models' learned {names}); or the equation "
                    "leaves something else out, or the classical fit did not find its best "
                    "constants."]
        return [head + "Either the equation leaves something out, or the classical fit did not "
                "find its best constants. If the equation should be complete, check it; for a "
                f"part you are unsure of, an unknown function such as f({self.equation.target}) lets "
                "the data fill it in."]

    def table(self) -> str:
        eq = self.equation
        if self.folds > 1:
            how = (f"{self.folds}-fold cross-validation" if self.split == "random" else
                   f"{self.folds} forecast origins (train on the past, score what comes next)")
            split_line = (f"split: {self.split}, {how}; errors are the mean over folds.\n"
                          f"       Returned models are retrained on all {self.n_train} points.")
        else:
            split_line = f"split: {self.split}, {self.n_train} points to train, {self.n_holdout} held out"
        lines = [f"equation: {eq.text}", f"          {eq.describe()}", split_line]
        if self.dropped:
            shown = ", ".join(map(str, self.dropped[:10])) + (", ..." if len(self.dropped) > 10 else "")
            lines.append(f"left out: {len(self.dropped)} row{'s' if len(self.dropped) > 1 else ''} with a "
                         f"missing or non-finite value (data rows {shown})")
        lines.append("")
        head = f"{'rank':<5}{'model':<34}{'held-out error':>15}{'time':>8}   fitted"
        lines += [head, "-" * len(head)]
        rank = {c.name: i + 1 for i, c in enumerate(self.ranked)}
        order = self.ranked + [c for c in self.candidates.values() if c.name not in rank]
        tied = {c.name for c in self.tied} if len(self.tied) > 1 else set()
        for c in order:
            if c.name in rank:
                fitted = ", ".join(_with_se(k, v, c.param_se.get(k)) for k, v in c.params.items()) or "-"
                if c.yardstick:
                    fitted = "yardstick, not an answer"
                mark = "=" if c.name in tied else ("y" if c.yardstick else " ")
                lines.append(f"{rank[c.name]:<3}{mark} {c.title:<34}{c.holdout_rmse:>15.4g}"
                             f"{c.seconds:>7.1f}s   {fitted}")
            else:
                lines.append(f"{'-':<5}{c.title:<34}   {c.status}")
        top = self.answers[0] if self.answers else None
        if top is not None:
            lines += ["", f"best: {self.best.title}. Held-out error is the RMS error on data the models never saw."]
            if tied:
                n = len(top.holdout_errors)
                lines.append(f"=     {len(tied)} models are within the noise of the lowest error on these "
                             f"{n} held-out points, so the data cannot tell them apart.")
                if self.pick == "lowest":
                    lines.append('      pick="lowest": the lowest error is returned anyway.')
                elif self.best is top and self.best.yours:
                    lines.append("      Yours has the lowest error and no built-in model is tied with it, "
                                 "so it is returned.")
                elif self.best is top and any(c.yours for c in self.tied):
                    lines.append("      The lowest is a built-in model and first in the tie order, so it "
                                 "is returned.")
                elif self.best is top:
                    lines.append("      The lowest is also the one the equation constrains most." if
                                 self.best.uses_equation else
                                 "      The lowest is also the simplest of the tied models.")
                elif top.yours and not self.best.yours:
                    lines.append(f"      Yours has the lowest error, but on a tie a built-in model is "
                                 f"returned (equationnet cannot see how constrained yours is); "
                                 f"pick=\"lowest\" would return {top.title}.")
                elif self.best.yours:
                    lines.append(f"      Of your tied models, one you marked as using the equation is "
                                 f"returned; pick=\"lowest\" would return {top.title}.")
                elif any(c.yours for c in self.tied):
                    lines.append(f"      The first built-in model in the tie order is returned; "
                                 f"pick=\"lowest\" would return {top.title}.")
                else:
                    which = ("The one the equation constrains most" if self.best.uses_equation else
                             "The simplest of the tied models (none of them uses the equation)")
                    lines.append(f"      {which} is returned; pick=\"lowest\" "
                                 f"would return {top.title}.")
        if tied:
            pooled = lambda c: float(np.sqrt(np.mean(c.holdout_errors ** 2)))   # what ties use
            built_tied = [c for c in self.ranked if c.name in tied and not c.yours]
            # below a tied built-in model both in the table's error and in the pooled one
            skipped = [c for c in self.ranked if c.yours and c.name not in tied and built_tied
                       and pooled(c) < max(map(pooled, built_tied))
                       and c.holdout_rmse < max(b.holdout_rmse for b in built_tied)]
            if skipped:
                lines.append(f"      {', '.join(c.title for c in skipped)}: not marked tied, though "
                             "built-in models with larger errors are. Your models are judged against "
                             "a noise level capped at the lowest error; built-in ones against a more "
                             "generous one, so that a tie goes to a built-in model.")
        yard = [c for c in self.ranked if c.yardstick]
        if yard:
            lines.append(f"y     {' and '.join(c.title for c in yard)}: yardstick{'s' if len(yard) > 1 else ''}, "
                         "never returned. The equation is only a training penalty there, so the curve "
                         "need not solve it; only the classical fit's curve is a solution of your "
                         "equation. Shown to compare, and used in the incomplete check.")
        lines += [f"note ({c.title}): {c.note}" for c in order if c.ok and c.note and not c.yardstick]
        lines += [f"note: {n}" for n in self.notes]
        lines += [f"equation may be incomplete: {n}" for n in self.equation_notes()]
        s = self.shape
        if s and s.get("status") == "ok" and s["p"] >= SHAPE_ALPHA:
            lines.append(f"leftover shape: residual ratio {s['ratio']:.3g}, p = {s['p']:.2g}: the classical "
                         "fit's leftover error looks like independent noise (a small missing term "
                         "can still hide in the noise).")
        elif s and s.get("status") != "ok":
            lines.append(f"leftover shape: {s['status']}.")
        mine =[c for c in self.candidates.values() if c.yours]
        if mine:
            lines.append(f"yours: {', '.join(c.name for c in mine)}, scored on the same held-out points "
                         "as the built-in models. Constants are shown only if your model has "
                         "fitted_params(), standard errors only if it has uncertainty(). Saved "
                         "scripts for yours are stubs: equationnet cannot write out code it did "
                         "not write.")
        if any(c.param_se for c in self.ranked if not c.yours):
            lines.append("+-: one standard error, if the equation is exactly right (a wrong or "
                         "approximate equation can be off by more).")
        if any(c.param_se for c in self.ranked if c.yours):
            lines.append("+- on your models: as your model's uncertainty() reports it.")
        lines += [f"not pinned down: {n}" for n in self.constant_notes()]
        lines += [f"models disagree: {n}" for n in self.disagreement_notes()]
        return "\n".join(lines)

    @property
    def constants(self) -> dict:
        """The classical fit's constants, {name: (value, standard error)}; {} when it did not
        run or the equation has none. These are the equation's own constants whichever model
        is returned (result.best may be a data-only model with none). The standard error
        assumes the equation is exactly right: read result.summary() before trusting them."""
        ef = self.candidates.get("equation_fit")
        if ef is None or not ef.ok:
            return {}
        return {k: (float(v), float(ef.param_se.get(k, float("nan")))) for k, v in ef.params.items()}

    def residuals(self):
        """The classical fit's leftover error on every data point, in order of the variable:
        a dict of arrays {variable: ..., "data": ..., "fit": ..., "leftover": ...}, ready to
        plot (leftover against the variable). Equations in one variable only. A smooth trend
        in the leftover is a missing term; a fine ripple is likely correlated noise."""
        ef = self.candidates.get("equation_fit")
        if ef is None or not ef.ok:
            raise RuntimeError("the classical fit did not run, so there are no residuals to show")
        if self._data is None or self._data[0].shape[1] != 1:
            raise RuntimeError("residuals() is for equations in one variable")
        X, y = self._data
        order = np.argsort(X[:, 0], kind="stable")
        fitted = np.asarray(ef.predict(X), float).ravel()
        v = self.equation.indep[0]
        return {v: X[order, 0], "data": y[order], "fit": fitted[order], "leftover": (y - fitted)[order]}

    def checks(self) -> dict:
        """Whether the equation-checks ran and what they found, for code:
        {"held_out": {...}, "leftover_shape": {...}}. Each has "ran" (bool), "warned" (bool)
        and either "why_not" or its numbers. Silence from a check that did not run is not
        silence from a check that passed."""
        ef = self.candidates.get("equation_fit")
        out = {}
        if ef is None or not ef.ok:
            why = "the classical fit did not run" if ef is None else f"the classical fit {ef.status}"
            return {"held_out": {"ran": False, "warned": False, "why_not": why},
                    "leftover_shape": {"ran": False, "warned": False, "why_not": why}}
        low = self.ranked[0] if self.ranked else None
        scored = ef.holdout_errors
        if scored is not None and len(scored) < INCOMPLETE_MIN_POINTS:
            out["held_out"] = {"ran": False, "warned": False,
                               "why_not": f"fewer than {INCOMPLETE_MIN_POINTS} held-out points"}
        else:
            out["held_out"] = {"ran": True, "warned": bool(self._held_out_notes()),
                               "ratio": (ef.holdout_rmse / low.holdout_rmse) if low else float("nan"),
                               "line": INCOMPLETE_RATIO, "tied": ef in self.tied}
        sh = self.shape or {"status": "not run: so far only for equations in one variable without "
                                      "an unknown function"}
        if sh.get("status") == "ok":
            out["leftover_shape"] = {"ran": True, "warned": sh["p"] < SHAPE_ALPHA, "ratio": sh["ratio"],
                                     "p": sh["p"], "alpha": SHAPE_ALPHA}
        else:
            out["leftover_shape"] = {"ran": False, "warned": False,
                                     "why_not": sh["status"].removeprefix("not run: ")}
        return out

    def summary(self) -> str:
        """The answer in plain words, from the same numbers as the table: does the equation
        fit your data, does it beat no equation, what are its constants, what is returned."""
        if not self.ranked:
            return "verdict:   no model finished; the table says why for each."
        ef = self.candidates.get("equation_fit")
        ck = self.checks()
        warned = [k for k, v in ck.items() if v["warned"]]
        lines = []
        pad = "\n           "
        if ef is None or not ef.ok:
            why = "it was left out of models" if ef is None else ef.status
            lines.append(f"verdict:   your equation itself was not checked: the classical fit did not "
                         f"run ({why}).")
        elif warned:
            names = {"held_out": "held-out error", "leftover_shape": "leftover shape"}
            lines.append(f"verdict:   your equation, as written, looks incomplete for this data: "
                         f"{len(warned)} check{'s' if len(warned) > 1 else ''} "
                         f"({', '.join(names[k] for k in warned)}) say{'' if len(warned) > 1 else 's'} so; see "
                         f"'equation may be incomplete' below.")
        elif not ck["held_out"]["ran"] and not ck["leftover_shape"]["ran"]:
            lines.append(f"verdict:   not checked: neither equation check ran (held-out: "
                         f"{ck['held_out']['why_not']}; leftover shape: "
                         f"{ck['leftover_shape']['why_not']}). The constants below assume the "
                         "equation is right.")
        else:
            h, sh = ck["held_out"], ck["leftover_shape"]
            if not h["ran"]:
                head = f"the held-out check did not run ({h['why_not']})"
            elif h["tied"]:
                head = "the classical fit is within the noise of the lowest held-out error"
            else:
                head = (f"the classical fit's held-out error is {h['ratio']:.2g} times the lowest, "
                        f"under the {INCOMPLETE_RATIO:g}x line that warns")
            if sh["ran"]:
                head += f", and its leftover error looks like noise (p = {sh['p']:.2g})"
            else:
                head += f"; the leftover-shape check did not run ({sh['why_not']})"
            lines.append(f"verdict:   no sign your equation is wrong: {head}.{pad}Not proof it is "
                         "complete: a small missing term can hide in the noise, and a constant you "
                         "know from elsewhere is the best cross-check.")
        dom = [c for c in self.answers if not c.uses_equation]
        if ef is not None and ef.ok and dom and np.isfinite(ef.holdout_rmse):
            n = dom[0]
            tied = {c.name for c in self.tied}
            if ef.name in tied and n.name in tied:
                lines.append(f"           Against no equation: the data cannot tell whether it helps "
                             f"(tied with {n.title} on the held-out points).")
            elif ef.holdout_rmse < n.holdout_rmse:
                lines.append(f"           Against no equation: it helps; the best data-only model "
                             f"({n.title}) is off by {n.holdout_rmse / ef.holdout_rmse:.2g} times as much "
                             "on the held-out points.")
            else:
                lines.append(f"           Against no equation: data-only models predict the held-out "
                             f"points better ({n.title}: {ef.holdout_rmse / n.holdout_rmse:.2g} times "
                             "smaller error).")
        consts = self.constants
        if consts:
            vals = ", ".join(_with_se(k, v, se if np.isfinite(se) or se == float("inf") else None)
                             for k, (v, se) in consts.items())
            loose = [p for p, (parts, *_rest) in self._constant_checks().items() if parts]
            split = [p for p, (parts, spread, *_r) in self._constant_checks().items() if spread and not parts]
            if warned:
                tag = "mean little while the equation looks incomplete, however small the +-"
            elif loose:
                tag = f"not pinned down: {', '.join(loose)} (see 'not pinned down' below)"
            elif split:
                tag = f"the equation models disagree on {', '.join(split)} (see 'models disagree' below)"
            else:
                tag = "+- is one standard error, if the equation is exactly right"
            lines.append(f"constants: {vals}  [{tag}]")
        elif ef is not None and ef.ok:
            lines.append("constants: none to fit.")
        for name in (self.equation.ufunc_names if self.equation.ufuncs else []):
            try:
                lines.append("learned:   " + self._learned_line(name))
            except Exception:                 # never let the summary fail on this line
                pass
        b = self.best
        if self.pick == "lowest" or b is self.answers[0]:
            why = "the lowest held-out error"
        else:
            why = ("tied with the lowest error and the one the equation constrains most" if
                   b.uses_equation else "tied with the lowest error and the simplest of the tied models")
        use = "" if b.uses_equation else ", for predictions; it does not use your equation"
        lines.append(f"returned:  {b.title} (result.best): {why}{use}.")
        return "\n".join(lines)

    def _learned_from(self):
        """The model whose learned functions are shown: the returned one if it uses the
        equation, else the classical fit, else the best equation model that ran."""
        def has(c):
            return c is not None and c.ok and c.uses_equation and \
                "learned_function" in (c.namespace or {})
        if has(self.best):
            return self.best
        ef = self.candidates.get("equation_fit")
        if has(ef):
            return ef
        return next((c for c in self.ranked if has(c)), None)

    def _argument_range(self, name):
        """(argument text, low, high) of the unknown function over the data."""
        import sympy as sp
        u = next(u for u in self.equation.ufuncs if u.name == name)
        X, y = self._data
        env = {self.equation.target: y, **{v: X[:, i] for i, v in enumerate(self.equation.indep)}}
        try:
            fn = sp.lambdify([sp.Symbol(k) for k in env], u.arg, "numpy")
            z = np.broadcast_to(np.asarray(fn(*env.values()), float), y.shape)
        except Exception:
            z = y
        z = z[np.isfinite(z)]
        return str(u.arg), float(z.min()), float(z.max())

    def learned(self, name: str | None = None, points: int = 50) -> dict:
        """An unknown function the fit learned (f in u_t = f(u)), on a grid over the range
        its argument takes in your data: {argument: grid, name: values, "model": title}.
        From the returned model if it uses the equation, else the classical fit. Outside
        the data's range the values are guesses."""
        if not self.equation.ufuncs:
            raise RuntimeError("the equation has no unknown function to learn")
        name = name or self.equation.ufunc_names[0]
        if name not in self.equation.ufunc_names:
            raise ValueError(f"no unknown function {name!r}; the equation has "
                             f"{', '.join(self.equation.ufunc_names)}")
        c = self._learned_from()
        if c is None or self._data is None:
            raise RuntimeError("no model that uses the equation ran, so nothing was learned")
        arg, lo, hi = self._argument_range(name)
        z = np.linspace(lo, hi, points)
        return {arg: z, name: np.asarray(c.learned_function(name, z), float), "model": c.title}

    def _learned_line(self, name):
        d = self.learned(name, points=5)
        arg, model = next(k for k in d if k not in (name, "model")), d["model"]
        z, v = d[arg], d[name]
        where = f"over {arg} = {z[0]:.4g} to {z[-1]:.4g}, the range in your data"
        ef = self.candidates.get("equation_fit")
        if ef is not None and model == ef.title:
            zz = np.linspace(z[0], z[-1], 4)
            coef = np.polynomial.polynomial.polyfit(zz, self.learned(name, 4)[name], 3) \
                if z[0] < z[-1] else [v[0], 0, 0, 0]
            formula = f"{coef[0]:.4g}" + "".join(
                f" {'-' if c < 0 else '+'} {abs(c):.4g}*{arg}" + (f"^{k}" if k > 1 else "")
                for k, c in enumerate(coef) if k)
            return (f"{name}({arg}) = {formula}  [a cubic, from {model}; {where}; outside it a "
                    f"guess; result.learned() gives it on a grid]")
        pairs = ", ".join(f"{name}({a:.4g}) = {b:.4g}" for a, b in zip(z, v))
        return (f"{pairs}  [from {model}; {where}; outside it a guess; result.learned() gives it "
                "on a grid]")

    def __repr__(self) -> str:
        return self.summary() + "\n\n" + self.table()

    def _repr_html_(self) -> str:
        import html
        return "<pre>" + html.escape(repr(self)) + "</pre>"

    def save_scripts(self, folder) -> list[Path]:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        return [c.save(folder / f"{c.name}.py") for c in self.candidates.values() if c.script]


def example_data(name: str = "spring") -> Path:
    """Path of an example data file shipped with equationnet.

    "spring": 40 noisy points of a damped spring, u_tt + c*u_t + k*u = 0 with c = 0.3,
    k = 4 and noise standard deviation 0.05 (columns t, u).
    "predator_prey": 100 noisy points of simulated rabbits R and foxes F, a system of two
    equations, R' = a*R - b*R*F and F' = c*R*F - d*F with a = 1, b = 0.1, c = 0.075,
    d = 1.5 and noise standard deviations 0.5 and 0.3 (columns t, R, F).

        result = en.fit("u_tt + c*u_t + k*u = 0", en.example_data("spring"))
        result = en.fit(["R' = a*R - b*R*F", "F' = c*R*F - d*F"], en.example_data("predator_prey"))
    """
    from importlib import resources
    files = {"spring": "spring.csv", "predator_prey": "predator_prey.csv"}
    if name not in files:
        raise ValueError(f"no example {name!r}; examples: {', '.join(files)}")
    return Path(str(resources.files("equationnet").joinpath("data", files[name])))


MIN_POINTS = 5     # fewest data points a fit is attempted on
_MISSING = {"", "nan", "na", "n/a", "null", "none", "-"}


def _number(cell: str, row: int, col: str) -> float:
    c = cell.strip()
    if c.lower() in _MISSING:
        return float("nan")
    try:
        return float(c)
    except ValueError:
        raise ValueError(f"data row {row}, column '{col}': {c!r} is not a number") from None


def _read_csv(path) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no such file: {path}")
    raw = path.read_bytes()
    if raw[:2] == b"PK" or path.suffix.lower() in (".xlsx", ".xls", ".ods"):
        raise ValueError(f"{path.name} is a spreadsheet file; equationnet reads CSV. In the "
                         "spreadsheet program: File > Save As > CSV (comma separated)")
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8-sig")               # -sig: Excel's byte-order mark
        except UnicodeDecodeError:
            text = raw.decode("latin-1")                 # older Excel exports
    import io
    rows = [r for r in csv.reader(io.StringIO(text, newline="")) if any(c.strip() for c in r)]
    if not rows:
        raise ValueError(f"{path.name} is empty")
    head = rows[0]
    # Excel often adds empty unnamed columns at the right: they hold nothing, so they go;
    # an unnamed column WITH values cannot be used and is named by its position
    keep = []
    for j, h in enumerate(head):
        if h.strip():
            keep.append(j)
        elif any(j < len(r) and r[j].strip() for r in rows[1:]):
            raise ValueError(f"column {j + 1} of {path.name} has values but no name in the header")
    if len(keep) < len(head):
        rows = [[r[j] if j < len(r) else "" for j in keep] for r in rows]
        head = rows[0]
    if len(head) == 1:
        for sep, word in ((";", "semicolons"), ("\t", "tabs"), ("|", "'|'")):
            if sep in head[0]:
                raise ValueError(f"{path.name} seems to separate values with {word}; "
                                 "equationnet reads comma-separated files (save as CSV with commas)")
    names = [h.strip() for h in head]
    if all(re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", n) for n in names):
        raise ValueError(f"{path.name} has no header row (its first line is numbers). Add a first "
                         f"line naming the columns, e.g. t,u")
    if len(set(names)) != len(names):
        raise ValueError(f"{path.name} has a repeated column name: {', '.join(names)}")
    body = rows[1:]
    if not body:
        raise ValueError(f"{path.name} has a header but no data rows (need at least {MIN_POINTS} points)")
    cols = {n: [] for n in names}
    text = {}                 # column -> the first cell that is not a number
    for i, r in enumerate(body, start=1):
        if len(r) != len(names):
            raise ValueError(f"data row {i} of {path.name} has {len(r)} values; the header has {len(names)}")
        for n, cell in zip(names, r):
            if n in text:
                continue
            try:
                cols[n].append(_number(cell, i, n))
            except ValueError as exc:
                text[n] = str(exc)
    out = {n: (_Text(text[n]) if n in text else np.asarray(v, float)) for n, v in cols.items()}
    empty = [n for n, v in out.items() if not isinstance(v, _Text) and not np.isfinite(v).any()]
    if empty:
        raise ValueError(f"column(s) {', '.join(map(repr, empty))} of {path.name} have no values; "
                         "remove them")
    return out


class _Text(str):
    """A data column that is not numbers (a label, a date): it stops the fit only if the
    equation uses it. Holds the message saying which cell is not a number."""


def _columns_from(data) -> dict[str, np.ndarray]:
    if isinstance(data, (str, Path)):
        return _read_csv(data)
    if isinstance(data, (np.ndarray, list, tuple)):
        raise ValueError("data needs column names: pass a dict such as {'t': t, 'u': u}, a pandas "
                         "DataFrame, or a CSV path (a bare array or list has no names, so "
                         "equationnet cannot tell which column is which)")
    items = [(str(c), data[c]) for c in data.columns] if hasattr(data, "columns") else \
        [(str(k), v) for k, v in dict(data).items()]
    cols = {}
    for name, v in items:
        try:
            cols[name] = np.asarray(v, float).ravel()
        except (TypeError, ValueError):
            cols[name] = _Text(f"column '{name}' contains values that are not numbers")
    lengths = {n: len(v) for n, v in cols.items() if not isinstance(v, _Text)}
    if len(set(lengths.values())) > 1:
        raise ValueError("the columns have different lengths: " +
                         ", ".join(f"{n} {k}" for n, k in lengths.items()))
    return cols


def _load_data(data, target: str, columns: dict | None = None, equation: str = ""):
    """Accepts a CSV path, a dict of columns, or a pandas DataFrame. Rows with a missing
    or non-finite value are left out and their (1-based) row numbers returned, so the
    result can say so; nothing else is changed or dropped. columns renames data columns
    to the equation's names ({equation name: data column}); with no mapping and a single
    variable column whose name is not one letter, an equation in primes (u') or in one
    derivative letter (u_t) reads that column as the letter. Returns (variables, X, y,
    dropped rows, {equation name: data column} for every renamed column)."""
    cols = _columns_from(data)
    check_name(target, "target")
    if equation:
        from .parse import normalize
        try:
            equation = normalize(equation)[0]       # du/dt as u_t etc., so the checks below see it
        except Exception:
            pass
    aliases = {}
    bare = {}                 # "temp" -> "temp (C)": a mapping may name a column without its unit
    for c in cols:
        m = re.fullmatch(r"\s*([A-Za-z]\w*)\s*[(\[][^)\]]*[)\]]\s*", c)
        if m and m.group(1) not in cols:
            bare[m.group(1)] = c
    for new, old in (columns or {}).items():
        check_name(str(new), "name in columns")
        old = bare.get(old, old)
        if old not in cols:
            raise ValueError(f"columns maps {new!r} to {old!r}, but the data has no column {old!r} "
                             f"(columns: {', '.join(cols)})")
        if new != old and new in cols and new not in (columns or {}).values():
            raise ValueError(f"columns maps {new!r} to {old!r}, but the data already has a column "
                             f"{new!r}")
        aliases[str(new)] = old
    if aliases:
        back = {old: new for new, old in aliases.items()}
        cols = {back.get(c, c): v for c, v in cols.items()}
    units = {}
    for c in list(cols):          # "t (s)", "temp [C]": the name before the unit
        m = re.fullmatch(r"\s*([A-Za-z]\w*)\s*[(\[][^)\]]*[)\]]\s*", c)
        if m and m.group(1) not in cols:
            units[m.group(1)] = c
    if units:
        cols = {next((k for k, v in units.items() if v == c), c): v for c, v in cols.items()}
        aliases.update(units)
    guessed = None
    if target not in cols and equation:
        text = equation
        named = set(re.findall(r"\b([A-Za-z]\w*)'", text)) | \
            {m for m, _ in re.findall(r"\b([A-Za-z][A-Za-z0-9]*)_([A-Za-z]+)\b", text)}
        hits = [c for c in cols if c in named]
        if len(hits) == 1:
            guessed, target = hits[0], hits[0]
    if target not in cols:
        others = [c for c in cols]
        hint = ""
        named_eq = set(re.findall(r"\b([A-Za-z]\w*)'", equation)) | \
            {m for m, _ in re.findall(r"\b([A-Za-z][A-Za-z0-9]*)_([A-Za-z]+)\b", equation)}
        name = target if target in named_eq or len(named_eq) != 1 else next(iter(named_eq))
        if len(others) == 2:
            shown = others[1]
            hint = (f" If '{shown}' is what you measured: columns={{'{name}': '{shown}'}} "
                    f"keeps the equation as written, or target='{shown}' with that name in the "
                    "equation.")
        raise ValueError(f"the data has no column '{target}' (columns: {', '.join(cols)}).{hint or ' Name the measured column with target=... (and use that name in the equation), or map it with columns=...'}")
    if isinstance(cols[target], _Text):
        raise ValueError(str(cols[target]))
    left_out, time_guess, why, time_letter = [], None, "", "t"
    others = [c for c in cols if c != target]
    if equation and len(others) > 1:
        names = set(re.findall(r"[A-Za-z]\w*", equation))
        primes = bool(re.search(rf"\b{re.escape(target)}'", equation))
        letters = set("".join(re.findall(rf"\b{re.escape(target)}_([A-Za-z]+)\b", equation)))
        if primes:
            letters.add("t")
        used = [c for c in others if c in names or c in letters]
        if not used and len(letters) == 1:
            # the one variable, under another name: the column that always increases
            numeric = [c for c in others if not isinstance(cols[c], _Text)]
            rising = [c for c in numeric if len(cols[c]) > 1 and
                      np.all(np.diff(cols[c][np.isfinite(cols[c])]) > 0)]
            letter = next(iter(letters))
            timeish = [c for c in rising if letter == "t" and re.search(
                r"(?i)(^|[_\s(])(t|time|times?|secs?|seconds?|s|mins?|minutes?|h|hrs?|hours?|days?|"
                r"ms|us|ns|years?)($|[_\s)])|time", aliases.get(c, c))]
            if len(numeric) == 1:
                used = numeric
            elif len(rising) == 1:
                used, time_guess = rising, rising[0]
                why = "the only column that always increases"
            elif len(timeish) == 1:
                used, time_guess = timeish, timeish[0]
                why = "of the columns that always increase, the one named like a time"
            else:
                pick = (timeish or rising or numeric or others)[0]
                raise ValueError(
                    f"the equation's variable is {letter}, and the data has no column {letter}; "
                    f"columns besides {target}: {', '.join(others)}. Say which one it is, e.g. "
                    f"columns={{'{letter}': '{aliases.get(pick, pick)}'}}; the others are then left out.")
            time_letter = letter
        if used:
            left_out = [c for c in others if c not in used]
            kept = [cols[c] for c in used if not isinstance(cols[c], _Text)]
            numeric_out = [c for c in left_out if not isinstance(cols[c], _Text)]
            if numeric_out and kept and len(kept) == len(used):
                pts = np.column_stack(kept)
                pts = pts[np.all(np.isfinite(pts), 1)]
                if len(np.unique(pts, axis=0)) < len(pts):
                    # without them, points repeat (the same t more than once): u depends on them
                    names_out = ", ".join(repr(aliases.get(c, c)) for c in numeric_out)
                    names_in = ", ".join(repr(aliases.get(c, c)) for c in used)
                    raise ValueError(
                        f"column(s) {names_out} are not in the equation '{equation}', and without "
                        f"them the same {names_in} value appears more than once, so {target} "
                        f"seems to depend on them. If it does, the equation must say how; "
                        "otherwise remove them from the data")
            cols = {c: v for c, v in cols.items() if c not in left_out}
    for c in cols:
        if isinstance(cols[c], _Text):
            raise ValueError(str(cols[c]))
    indep = [c for c in cols if c != target]
    if len(indep) == 1 and len(indep[0]) > 1 and indep[0] not in aliases.values() and equation:
        letter = None
        if re.search(rf"\b{re.escape(target)}'", equation):
            letter = "t"
        else:
            used = set("".join(re.findall(rf"\b{re.escape(target)}_([A-Za-z]+)\b", equation)))
            if len(used) == 1:
                letter = used.pop()
        if letter and letter not in cols:
            aliases[letter] = aliases.pop(indep[0], indep[0])      # "time (s)" -> time -> t: say t = time (s)
            cols = {(letter if c == indep[0] else c): v for c, v in cols.items()}
            indep = [letter]
    for name in cols:
        check_name(name, "column")
    if not indep:
        raise ValueError(f"the data needs at least one variable column besides '{target}' (e.g. t)")
    X = np.column_stack([cols[c] for c in indep])
    y = cols[target]
    keep = np.all(np.isfinite(X), 1) & np.isfinite(y)
    dropped = [int(i) + 1 for i in np.flatnonzero(~keep)]
    if keep.sum() < MIN_POINTS:
        raise ValueError(f"need at least {MIN_POINTS} data points with every value present; "
                         f"got {int(keep.sum())}")
    return indep, X[keep], y[keep], dropped, aliases, guessed, left_out, (time_guess, why, time_letter)


def _tcol(indep, time=None):
    if time is not None:
        return indep.index(time)
    return indep.index("t") if "t" in indep else len(indep) - 1


def _time_slices(t, holdout):
    """Distinct times, and how many of the last ones a forecast holds out. Counting
    distinct times (not points) keeps whole time slices together on gridded data,
    where every time repeats once per position."""
    ut = np.unique(t)
    if len(ut) < 2:
        raise ValueError("a forecast split needs at least 2 distinct times")
    return ut, max(1, int(round(holdout * len(ut))))


def _check_train(train, what):
    if train.sum() < 3:
        raise ValueError(f"{what} leaves {int(train.sum())} point(s) to train on; at least 3 are "
                         "needed (use a smaller holdout or fewer folds)")


def _split(X, y, indep, split, holdout, seed, time=None):
    """One held-out split. Returns (train mask, test mask)."""
    n = len(y)
    n_out = max(1, int(round(holdout * n)))
    if split == "random":
        idx = np.random.default_rng(seed).permutation(n)
        test = np.zeros(n, bool)
        test[idx[:n_out]] = True
    elif split == "forecast":
        t = X[:, _tcol(indep, time)]
        ut, k_out = _time_slices(t, holdout)
        test = t >= ut[-k_out]
    else:
        raise ValueError("split must be 'random' or 'forecast'")
    _check_train(~test, f"holdout={holdout} with split='{split}'")
    return ~test, test


def _folds(X, y, indep, split, holdout, seed, k, time=None):
    """Cross-validation folds as a list of (train mask, test mask).

    random   : k-fold, every point scored once.
    forecast : k forecast origins. Each trains on everything before its window and
               scores the next `holdout` share of the distinct times; the first origin
               is the ordinary forecast split and each earlier one steps back by a whole
               window, so no point is scored twice."""
    n = len(y)
    if split == "random":
        if k > n:
            raise ValueError(f"cv={k} folds need at least {k} points; got {n}")
        idx = np.random.default_rng(seed).permutation(n)
        out = []
        for part in np.array_split(idx, k):
            test = np.zeros(n, bool)
            test[part] = True
            _check_train(~test, f"cv={k}")
            out.append((~test, test))
        return out
    if split == "forecast":
        t = X[:, _tcol(indep, time)]
        ut, k_out = _time_slices(t, holdout)
        out = []
        for j in range(k):
            end = len(ut) - j * k_out
            start = end - k_out
            if start < 2:
                raise ValueError(f"cv={k} forecast origins of {k_out} time(s) each need more than "
                                 f"{k * k_out + 1} distinct times; there are {len(ut)}. Use fewer "
                                 "folds or a smaller holdout")
            test = (t >= ut[start]) & (t <= ut[end - 1])
            train = t < ut[start]
            _check_train(train, f"cv={k} forecast origin {j + 1}")
            out.append((train, test))
        return out
    raise ValueError("split must be 'random' or 'forecast'")


SMALL_DATA = 50   # below this many points, cv="auto" cross-validates

# Models run in this fixed order, each printing its result as it finishes: the
# quick data-only baselines first, then the equation models (the data-only network
# runs between the physics polynomial and the PINN).
RUN_ORDER = ["poly", "spline", "equation_fit", "poly_physics", "nn", "pinn"]


def _n_folds(cv, split, n):
    if cv == "auto":
        return (5 if split == "random" else 3) if n < SMALL_DATA else 1
    if isinstance(cv, bool) or not isinstance(cv, (int, np.integer)):
        raise ValueError(f"cv must be 'auto' or a whole number of folds (1 = one held-out split), "
                         f"not {cv!r}")
    k = int(cv)
    if k < 1:
        raise ValueError("cv must be 'auto' or a whole number of folds (1 = one held-out split)")
    return k


def _as_points(at, indep, with_extra=False, aliases=None):
    """predict_at as an (n, len(indep)) array, from an array, dict, DataFrame or CSV path.
    A column may carry the equation's name or the data's (aliases: equation name -> data
    column). with_extra: also return the names of columns that are not variables (ignored)."""
    extra = []
    if isinstance(at, (str, Path)):
        at = _read_csv(at)
    if hasattr(at, "columns") or isinstance(at, dict):
        cols = list(at.columns) if hasattr(at, "columns") else list(at)
        ren = {v: (aliases or {}).get(v) for v in indep
               if v not in cols and (aliases or {}).get(v) in cols}
        if ren:
            at = {**{c: at[c] for c in cols}, **{v: at[o] for v, o in ren.items()}}
        for v in indep:
            if v in at and isinstance(at[v], _Text):
                raise ValueError(f"predict_at: {at[v]}")
        missing = [v for v in indep if v not in at]
        if missing:
            raise ValueError(f"predict_at has no column {', '.join(missing)} "
                             f"(it needs the data's variables: {', '.join(indep)})")
        a = np.column_stack([np.asarray(at[v], float) for v in indep])
        extra = [str(c) for c in (at.columns if hasattr(at, "columns") else at)
                 if c not in indep and c not in ren.values()]
    else:
        a = np.asarray(at, float)
        a = a.reshape(-1, 1) if a.ndim == 1 and len(indep) == 1 else np.atleast_2d(a)
        if a.shape[1] != len(indep):
            raise ValueError(f"predict_at needs {len(indep)} columns ({', '.join(indep)})")
    if not np.all(np.isfinite(a)):
        raise ValueError("predict_at contains a missing or non-finite value")
    return (a, extra) if with_extra else a


def _run_script(script: str, name: str) -> dict:
    ns: dict = {"__name__": f"equationnet_{name}"}
    exec(compile(script, f"<equationnet:{name}>", "exec"), ns)
    return ns


def _train_eval(script, name, X, y, train, test, seed, domain):
    """Run a model script, train on `train`; returns (namespace, state, train rmse,
    test rmse, test residuals)."""
    ns = _run_script(script, name)
    kwargs = {"seed": seed}
    if "domain" in inspect.signature(ns["train"]).parameters:
        # enforce the equation wherever predictions are wanted (locations only,
        # never the held-out values)
        kwargs["domain"] = domain
    state = ns["train"](X[train], y[train], **kwargs)

    def resid(m):
        return ns["predict"](state, X[m]) - y[m]

    def rmse(r):
        return float(np.sqrt(np.mean(r ** 2))) if len(r) else float("nan")

    r_test = resid(test)
    return ns, state, rmse(resid(train)), rmse(r_test), r_test


# ---- your own models (YourModel) --------------------------------------------

def _is_model(obj) -> bool:
    return isinstance(obj, YourModel) or callable(getattr(obj, "predict", None)) or callable(obj)


def _model_items(models) -> list:
    if isinstance(models, (str, YourModel)):
        return [models]
    if isinstance(models, (list, tuple)):
        return list(models)
    if _is_model(models):
        return [models]
    return list(models)


def _your_models(items: list, taken: set) -> list:
    """Check the user's models; returns [(name, YourModel, trains)]. trains is False for
    a plain function, which is used as it is."""
    out = []
    for i, m in enumerate(items, 1):
        ym = m if isinstance(m, YourModel) else YourModel(m)
        obj = ym.model
        if isinstance(obj, type):
            raise ValueError(f"models: pass an instance of your model, e.g. {obj.__name__}(), "
                             f"not the class {obj.__name__}")
        trains = callable(getattr(obj, "fit", None)) and callable(getattr(obj, "predict", None))
        if not trains and not callable(obj):
            raise ValueError(f"models: {type(obj).__name__} is not a model. Pass a built-in model's "
                             f"name ({', '.join(MODELS)}), an object with fit(X, y) and predict(X) "
                             "methods, or a function predict(X)")
        name = ym.name if ym.name is not None else (
            type(obj).__name__ if trains else getattr(obj, "__name__", ""))
        name = str(name)
        if ym.name is None and name in ("", "<lambda>", "function"):
            name = f"your_model_{i}"
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,39}", name):
            bad = sorted({ch for ch in name if not (ch.isascii() and (ch.isalnum() or ch in "_-"))})
            why = (f" (it contains {', '.join(map(repr, bad))})" if bad else
                   " (it is too long)" if len(name) > 40 else " (it must start with a letter or '_')")
            raise ValueError(f"models: the name {name!r} cannot be used{why}; use letters, digits, "
                             "'_' or '-', starting with a letter or '_', at most 40 characters "
                             "(en.custom(model, name=...))")
        if name in MODELS:
            raise ValueError(f"models: {name!r} is the name of a built-in model; give yours another "
                             "name with en.custom(model, name=...)")
        if name in taken:
            raise ValueError(f"models: two models are called {name!r}; give yours another name with "
                             "en.custom(model, name=...)")
        taken.add(name)
        out.append((name, ym, trains))
    return out


def _predictions(p, n: int, what: str) -> np.ndarray:
    a = np.asarray(p, float)
    if a.ndim > 1 and a.size == n:
        a = a.reshape(-1)
    if a.ndim != 1 or len(a) != n:
        raise ValueError(f"{what} returned an array of shape {np.shape(p)} for {n} points; "
                         f"it must return {n} values, one per row of X")
    return a


def _your_namespace(trains: bool) -> dict:
    if trains:
        def predict(state, X):
            return _predictions(state.predict(X), len(X), "predict(X)")
    else:
        def predict(state, X):
            return _predictions(state(X), len(X), "your function")

    def fitted_params(state):
        f = getattr(state, "fitted_params", None)
        return {str(k): float(v) for k, v in f().items()} if callable(f) else {}

    def uncertainty(state):
        f = getattr(state, "uncertainty", None)
        return {str(k): float(v) for k, v in f().items()} if callable(f) else {}

    return {"predict": predict, "fitted_params": fitted_params, "uncertainty": uncertainty}


def _train_eval_yours(ym: YourModel, trains: bool, X, y, train, test):
    """Train a fresh copy of the user's model on `train`; same returns as _train_eval."""
    ns = _your_namespace(trains)
    if trains:
        try:
            state = copy.deepcopy(ym.model)
        except Exception as exc:
            raise TypeError(f"your model could not be copied ({type(exc).__name__}: {exc}); "
                            "equationnet trains a fresh copy for every held-out split") from None
        state.fit(X[train], y[train])
    else:
        state = ym.model

    def rmse(r):
        return float(np.sqrt(np.mean(r ** 2))) if len(r) else float("nan")

    r_test = ns["predict"](state, X[test]) - y[test] if test.any() else np.zeros(0)
    r_train = ns["predict"](state, X[train]) - y[train]
    return ns, state, rmse(r_train), rmse(r_test), r_test


def _stub(name: str, ym: YourModel, trains: bool, indep: list, target: str) -> str:
    """The saved 'script' for a model of yours: how it was scored, not the model itself."""
    obj = ym.model
    src = type(obj) if trains else obj
    mod, qual = getattr(src, "__module__", None), getattr(src, "__qualname__", "")
    top = qual.split(".")[0]
    if mod and mod != "__main__" and top and "<" not in qual:
        # sklearn.ensemble._gb -> sklearn.ensemble: private submodules are not where users import from
        parts = mod.split(".")
        while len(parts) > 1 and parts[-1].startswith("_"):
            parts.pop()
        imp = f"# from {'.'.join(parts)} import {top}"
    else:
        imp = "# (defined in your own script or notebook: import it or paste it here)"
    args = "..."
    get_params = getattr(obj, "get_params", None)
    if trains and callable(get_params):
        try:
            args = ", ".join(f"{k}={v!r}" for k, v in get_params(deep=False).items())
        except Exception:
            pass
    how = ([f"# model = {qual}({args})",
            "# model.fit(X_train, y_train)     # with cv > 1, the returned model: all your data",
            "# predictions = model.predict(X)"] if trains else
           [f"# predictions = {qual or name}(X)   # used as it is; equationnet did not train it"])
    return "\n".join([
        f'"""{name}: your own model, as equationnet scored it.',
        "",
        "This is a stub, not a standalone script: equationnet cannot write out code it did not",
        "write. It records the model's class, its parameters where the model reports them",
        "(get_params()), and how it was trained and called. It does not record which points",
        "were held out: run en.fit again with the same data, split, holdout, cv and seed to",
        "get the same split.",
        '"""',
        imp,
        "",
        f"# X: one row per point, columns {', '.join(indep)} (in this order); y: {target}",
        *how,
        "",
    ])


def fit(equation: str, data, target: str = "u", known: dict | None = None,
        rules: dict | None = None, models: list[str] | str = "all", split: str = "random", holdout: float = 0.2,
        seed: int = 0, cv: int | str = 1, predict_at=None, config: dict | None = None,
        pick: str = "simplest", verbose: bool = True, columns: dict | None = None,
        noise: dict | None = None) -> Result:
    """Train every applicable model and rank them by error on held-out data.

    equation   : text, e.g. "u_tt + c*u_t + k*u = 0"
    data       : CSV path, dict of columns, or DataFrame; one column per variable plus the target
    known      : values for constants you already know, e.g. {"k": 4.0}
    rules      : signs and ranges you know, e.g. {"k": ">0", "L": (1, 10)}. Built into the
                 classical fit (equations in one variable): every value it can return obeys
                 them. The PINN and Polynomial + equation are not limited by them; without
                 an unknown function they are yardsticks, never returned (YARDSTICKS).
    models     : "all" (default), built-in model names, and your own models: anything with
                 fit(X, y) and predict(X), or a function predict(X); wrap one in
                 custom(model, name=..., uses_equation=...) to name it. Yours are scored
                 on the same held-out points, e.g. models=["all", my_model].
    split      : "random" (hold out random points) or "forecast" (hold out the end in time)
    cv         : 1 (default): one held-out split of `holdout`; models are trained on the rest.
                 k > 1: k-fold cross-validation (forecast: k forecast origins), then every
                 model is retrained on all the data. "auto": cross-validate only under 50
                 points (5 folds random, 3 forecast origins). Every model is trained
                 once per fold and once more on all the data, so it is off by default.
    predict_at : locations where you will want predictions (e.g. future times); models
                 that use the equation also enforce it there. Same columns as the data.
    config     : per-model settings, e.g. {"pinn": {"steps": 1000}}
    pick       : "simplest" (default): among models within the noise of the lowest
                 held-out error (two standard errors of its mean squared error), return
                 the one the equation constrains most (classical fit, physics
                 polynomial, PINN, then the data-only models). "lowest": the lowest error.
    columns    : your data's column names for the equation's names, e.g.
                 {"t": "time_s", "u": "temp_C"}, so you can write u' = -k*(u - Ta) whatever
                 the CSV header says. With one variable column, primes (u') read it as t
                 without this; the table says so.
    noise      : systems only: the noise level of each measured quantity, e.g.
                 {"R": 0.5, "F": 0.2}; otherwise estimated from the data.

    A list of two to four equations is a system (equationnet.system): one ODE in t per
    measured quantity, every quantity measured at the same times (one row per time).
    """
    if isinstance(equation, (list, tuple)):
        if target != "u":
            raise ValueError("target= is for one equation; in a system each equation's target is "
                             "the quantity whose derivative it gives")
        from .system import fit_system
        return fit_system(equation, data, known=known, rules=rules, models=models, split=split,
                          holdout=holdout, seed=seed, cv=cv, config=config, pick=pick,
                          verbose=verbose, columns=columns, noise=noise, predict_at=predict_at)
    if noise is not None:
        raise ValueError("noise= is for systems of equations (a list of equations) in this version")
    if pick not in ("simplest", "lowest"):
        raise ValueError('pick must be "simplest" or "lowest"')
    if not isinstance(holdout, (int, float)) or not 0 < holdout < 1:
        raise ValueError(f"holdout is the share of points held out: a number between 0 and 1 "
                         f"(e.g. 0.2), not {holdout!r}")
    names, others = [], []
    for m in _model_items(models):
        if isinstance(m, str):
            for n in (list(MODELS) if m == "all" else [m]):
                if n not in names:
                    names.append(n)
        else:
            others.append(m)
    unknown = [m for m in names if m not in MODELS]
    if unknown:
        raise ValueError(f"unknown model(s) {', '.join(map(repr, unknown))}; models: {', '.join(MODELS)}")
    yours = _your_models(others, set())
    unknown_cfg = [m for m in (config or {}) if m not in MODELS]
    if unknown_cfg:
        raise ValueError(f"config names unknown model(s) {', '.join(map(repr, unknown_cfg))}; "
                         f"models: {', '.join(MODELS)}")
    indep, X, y, dropped, aliases, guessed, left_out, (time_guess, why, time_letter) = _load_data(
        data, target, columns, equation)
    if guessed:
        target = guessed
    if len(indep) > 1 and re.search(rf"\b{re.escape(target)}'", equation):
        raise ValueError(f"{target}' is a derivative in the one time column, but the data has "
                         f"{len(indep)} columns besides {target} ({', '.join(indep)}). Remove the "
                         "columns the equation does not use, or name the time column t and write "
                         f"{target}_t (and {target}_x etc. for the others)")
    eq = parse_equation(equation, target=target, indep=indep, known=known)
    used = set().union(*eq.derivs.values()) | {str(s) for s in eq.residual.free_symbols}
    for u in eq.ufuncs:
        used |= {str(s) for s in u.arg.free_symbols}
    unused = [c for c in indep if c not in used]
    if unused:
        raise ValueError(f"column(s) {', '.join(map(repr, unused))} are not in the equation "
                         f"'{equation}'. If {target} depends on them the equation must say how; "
                         "otherwise remove them from the data")
    if len(y) - max(1, int(round(holdout * len(y)))) < 3:
        raise ValueError(f"holdout={holdout} leaves fewer than 3 of the {len(y)} points to train on")
    notes = [f"read {r}." for r in eq.readings]
    if guessed:
        notes.append(f"read '{guessed}' as the measured column (target), the one the equation "
                     "differentiates.")
    if time_guess:
        shown = aliases.get(indep[0], time_guess) if len(indep) == 1 else time_guess
        notes.append(f"read '{shown}' as the equation's variable {time_letter} ({why}); to "
                     f"choose another, pass columns={{'{time_letter}': ...}}.")
    aliases = {k: v for k, v in aliases.items() if k in indep or k == target}
    if left_out:
        notes.append(f"left out column{'s' if len(left_out) > 1 else ''} "
                     f"{', '.join(map(repr, left_out))}: not in the equation. If {target} depends "
                     f"on {'them' if len(left_out) > 1 else 'it'}, the equation must say how.")
    if aliases:
        notes.append("your columns, as the equation names them: " +
                     ", ".join(f"{new} = {old}" for new, old in aliases.items()) + ".")
    differentiated = set().union(*eq.derivs.values()) if eq.derivs else set()
    plain = [c for c in indep if c not in differentiated]
    if eq.derivs and plain:
        cols = ", ".join(plain)
        notes.append(f"{target} is treated as a function of {', '.join(indep)}, but the equation has "
                     f"no derivative in {cols}. If {cols} "
                     f"{'is another measured quantity' if len(plain) == 1 else 'are other measured quantities'} "
                     "(a second equation of a system, or a driving input such as "
                     "room temperature), equationnet does not support that yet, and the models "
                     f"below fit {target} as a surface over {', '.join(indep)}.")
    names.sort(key=lambda m: RUN_ORDER.index(m) if m in RUN_ORDER else len(RUN_ORDER))
    k = _n_folds(cv, split, len(y))
    if k == 1:
        folds = [_split(X, y, indep, split, holdout, seed, time=eq.time)]
        final = folds[0][0]                      # returned models: the training part
    else:
        folds = _folds(X, y, indep, split, holdout, seed, k, time=eq.time)
        final = np.ones(len(y), bool)            # returned models: all the data
    if predict_at is None:
        where = X
    else:
        pts, extra = _as_points(predict_at, indep, with_extra=True, aliases=aliases)
        if extra:
            notes.append(f"predict_at column(s) {', '.join(extra)} ignored: only the variables "
                         f"{', '.join(indep)} are locations")
        where = np.vstack([X, pts])
    domain = (where.min(0), where.max(0))
    config = dict(config or {})
    # the PINN and the physics polynomial are yardsticks where the classical fit's exact
    # solution applies: one variable, no unknown function (YARDSTICKS)
    exact = len(indep) == 1 and not eq.ufuncs
    if exact:
        try:
            render(eq, "equation_fit", None)
        except NotApplicable:
            exact = False
    if rules:
        check_rules(rules, eq)
        if len(indep) != 1:
            raise ValueError("rules (signs and ranges) are built into the classical fit for "
                             "equations in one variable only, so far")
        config["equation_fit"] = dict(config.get("equation_fit") or {}, rules=rules)
        loose = [m for m in names if m in YARDSTICKS and not exact]
        if loose:
            notes.append(f"rules ({', '.join(rules)}) are built into the classical fit only; the "
                         f"{' and '.join(MODELS[m].title for m in loose)} constants are not limited by them.")
    for m, cfg in config.items():        # check settings even for models not run this time
        if m not in names:
            try:
                render(eq, m, cfg)
            except NotApplicable:
                pass
    out: dict[str, Candidate] = {}
    for name in names:
        spec = MODELS[name]
        cand = Candidate(name, spec.title, spec.uses_equation, variables=tuple(indep), aliases=aliases,
                         yardstick=name in YARDSTICKS and exact)
        out[name] = cand
        try:
            cand.script = render(eq, name, config.get(name))
            if "\nDOMAIN = None" in cand.script:
                # the saved script enforces the equation where it was enforced when scored:
                # the data's range plus predict_at (it used to say None)
                lows, highs = ([float(v) for v in d] for d in domain)
                cand.script = cand.script.replace(
                    "\nDOMAIN = None", f"\nDOMAIN = [{lows!r}, {highs!r}]", 1)
        except NotApplicable as exc:
            cand.status = f"not applicable: {exc}"
            if verbose:
                print(f"  {spec.title:<34} {cand.status}")
            continue
        t0 = time.perf_counter()
        errors = []
        try:
            for i, (tr, te) in enumerate(folds):
                try:
                    ns, state, rm_tr, rm_te, r_te = _train_eval(cand.script, name, X, y, tr, te, seed, domain)
                except Exception as exc:
                    if k > 1:
                        raise RuntimeError(f"in fold {i + 1} of {k}: {type(exc).__name__}: {exc}") from exc
                    raise
                cand.fold_rmse.append(rm_te)
                errors.append(r_te)
            if k > 1:
                ns, state, rm_tr, _, _ = _train_eval(cand.script, name, X, y, final, ~final, seed, domain)
            cand.namespace, cand.state = ns, state
            cand.domain = (X[final].min(0), X[final].max(0))
            cand.train_rmse = rm_tr
            cand.holdout_rmse = float(np.mean(cand.fold_rmse))
            cand.fold_errors = errors
            cand.params = ns["fitted_params"](state)
            if "uncertainty" in ns:
                cand.param_se = ns["uncertainty"](state)
            if not np.isfinite(cand.holdout_rmse):
                cand.status = ("failed: the trained model predicts NaN or infinite values on held-out "
                               "points (training diverged; the equation may be undefined for some "
                               "values, e.g. log or sqrt of a negative number)")
        except Exception as exc:
            cand.status = f"failed: {type(exc).__name__}: {exc}"
            if verbose > 1:
                traceback.print_exc()
        cand.seconds = time.perf_counter() - t0
        if verbose:
            msg = f"{cand.holdout_rmse:.4g}" if cand.ok else cand.status
            print(f"  {spec.title:<34} {msg}  ({cand.seconds:.1f}s)")
    for name, ym, trains in yours:
        title = f"{name} (yours{', uses equation' if ym.uses_equation else ''})"
        cand = Candidate(name, title, ym.uses_equation, yours=True, variables=tuple(indep), aliases=aliases,
                         script=_stub(name, ym, trains, indep, target))
        out[name] = cand
        t0 = time.perf_counter()
        errors = []
        try:
            for i, (tr, te) in enumerate(folds):
                try:
                    ns, state, rm_tr, rm_te, r_te = _train_eval_yours(ym, trains, X, y, tr, te)
                except Exception as exc:
                    if k > 1:
                        raise RuntimeError(f"in fold {i + 1} of {k}: {type(exc).__name__}: {exc}") from exc
                    raise
                cand.fold_rmse.append(rm_te)
                errors.append(r_te)
            if k > 1:
                ns, state, rm_tr, _, _ = _train_eval_yours(ym, trains, X, y, final, ~final)
            cand.namespace, cand.state = ns, state
            cand.train_rmse = rm_tr
            cand.holdout_rmse = float(np.mean(cand.fold_rmse))
            cand.fold_errors = errors
            cand.params = ns["fitted_params"](state)
            cand.param_se = ns["uncertainty"](state)
            if not np.isfinite(cand.holdout_rmse):
                cand.status = "failed: your model predicts NaN or infinite values on held-out points"
        except Exception as exc:
            cand.status = f"failed: {type(exc).__name__}: {exc}"
            if verbose > 1:
                traceback.print_exc()
        cand.seconds = time.perf_counter() - t0
        if verbose:
            msg = f"{cand.holdout_rmse:.4g}" if cand.ok else cand.status
            print(f"  {title:<34} {msg}  ({cand.seconds:.1f}s)")
    n_test = int(round(np.mean([te.sum() for _, te in folds])))
    scored = sum(int(te.sum()) for _, te in folds)
    if scored < 5:
        notes.append(f"the ranking rests on only {scored} held-out point(s); treat it as a rough "
                     "guide (more data, a larger holdout, or cv=5 scores more points)")
    shape = None
    ref = out.get("equation_fit")
    if ref is not None and ref.ok:
        shape = (_shape_check(ref, X, y, indep[0]) if exact else
                 {"status": "not run: so far only for equations in one variable without an "
                            "unknown function"})
    return Result(eq, split, int(final.sum()), n_test, out, folds=k, pick=pick, dropped=dropped,
                  notes=notes, shape=shape, _data=(X, y))


def generate(equation: str, model: str = "pinn", target: str = "u", indep: list[str] | None = None,
             known: dict | None = None, config: dict | None = None) -> str:
    """Script for one model without any data: the training setup for this equation.
    config: this model's settings, e.g. {"steps": 1000}; the fit() form
    {"pinn": {"steps": 1000}} is accepted too."""
    eq = parse_equation(equation, target=target, indep=indep, known=known)
    if config and set(config) <= set(MODELS):
        others = [m for m in config if m != model]
        if others:
            raise ValueError(f"generate() writes one script ({model}); config also has settings for "
                             f"{', '.join(others)}, which would not be used")
        config = config.get(model, {})
    return render(eq, model, config)
