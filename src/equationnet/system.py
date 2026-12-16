"""Systems of equations: two to four ODEs in t, one per measured quantity (research/systems).

    en.fit(["R' = a*R - b*R*F", "F' = c*R*F - d*F"], "counts.csv")

Every quantity is measured at the same times. Each target's misfit is divided by its noise
level, so quantities of different sizes count alike; held-out errors are reported in noise
units (1 = the noise) and per quantity in its own units.
"""
from __future__ import annotations

import re
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import sympy as sp

from .codegen import _safe, _safe_expr, _unpack_lines, numpy_code, solved_for
from .models import MODELS, VERSION, NotApplicable, render
from .parse import EquationError, _deriv_name, check_name, normalize, parse_equation

SYSTEM_MODELS = ["poly", "spline", "equation_fit", "nn"]        # run order
NOT_FOR_SYSTEMS = {"pinn": "does not apply to systems in this version",
                   "poly_physics": "does not apply to systems in this version"}
SIMPLEST_FIRST = ["equation_fit", "poly", "spline", "nn"]
MIN_NOISE_ROWS = 50        # the difference estimate of the noise needs at least this many rows
SHAPE_ALPHA = 0.01         # split over the targets (Bonferroni), as in the single-equation check
INCOMPLETE_RATIO = 1.5
INCOMPLETE_MIN_POINTS = 3
CORE = Path(__file__).with_name("_system_core.py")


# ---- the typed system ----------------------------------------------------------------

@dataclass
class System:
    texts: list
    equations: list            # parse.Equation per target, TARGETS order
    targets: list
    order: dict
    states: list               # (name, target, derivative order)
    params: list
    params_of: list            # constants per equation
    known: dict
    exprs: dict                # target -> its highest derivative, solved (sympy)
    readings: list = field(default_factory=list)

    @property
    def text(self) -> str:
        return "; ".join(self.texts)

    def describe(self) -> str:
        parts = ["targets " + ", ".join(f"{t}(t)" for t in self.targets)]
        if self.params:
            parts.append("fit " + ", ".join(self.params))
        if self.known:
            parts.append("known " + ", ".join(f"{k}={v:g}" for k, v in self.known.items()))
        return "; ".join(parts)


def _derivative_names(src: str) -> dict:
    """{name: highest order} for names written with a derivative in t (u', u_t, u_tt)."""
    out = {}
    for m in re.finditer(r"\b([A-Za-z]\w*?)('+)", src):
        out[m.group(1)] = max(out.get(m.group(1), 0), len(m.group(2)))
    for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9]*)_(t+)\b", src):
        out[m.group(1)] = max(out.get(m.group(1), 0), len(m.group(2)))
    return out


def parse_system(texts, measured, known=None) -> System:
    """One equation per measured quantity; each equation's target is the quantity whose
    derivative it contains (its highest derivative is what it is solved for)."""
    known = dict(known or {})
    if not 2 <= len(texts) <= 4:
        raise EquationError(f"a system needs two to four equations in this version; got {len(texts)}")
    measured = set(measured)
    eqs, targets, readings = [], [], []
    for text in texts:
        if not isinstance(text, str):
            raise EquationError(f"each equation is text; got {text!r}")
        src, _ = normalize(text)
        alln = _derivative_names(src)
        dn = {k: v for k, v in alln.items() if k in measured}
        hidden = sorted(k for k in alln if k not in measured)
        if dn and hidden:
            raise EquationError(
                f"'{text}': {', '.join(hidden)} {'has' if len(hidden) == 1 else 'have'} a derivative "
                "but no data column. A quantity you did not measure cannot be fitted in this version")
        if not dn:
            names = sorted(_derivative_names(src))
            if names:
                raise EquationError(
                    f"'{text}': {', '.join(names)} {'has' if len(names) == 1 else 'have'} a derivative "
                    f"but no data column. A quantity you did not measure cannot be fitted in this "
                    f"version; if it is measured under another name, say so with columns="
                    f"{{'{names[0]}': '<column>'}}")
            raise EquationError(f"'{text}' has no derivative of a measured quantity (write e.g. R' = ...)")
        if len(dn) > 1:
            raise EquationError(
                f"'{text}' has derivatives of {', '.join(sorted(dn))}. In a system each equation "
                "gives one quantity's highest derivative, and the derivative of another quantity "
                "inside it is not supported in this version")
        tg = next(iter(dn))
        if tg in targets:
            raise EquationError(f"two equations give the derivative of {tg}; a system needs one "
                                "equation per measured quantity")
        used_known = {k: v for k, v in known.items() if re.search(rf"\b{re.escape(k)}\b", text)}
        eq = parse_equation(text, target=tg, indep=["t"], known=used_known)
        if eq.ufuncs:
            raise EquationError(f"'{text}': unknown functions ({', '.join(eq.ufunc_names)}) are not "
                                "supported in systems in this version")
        targets.append(tg)
        eqs.append(eq)
        readings += eq.readings
    unused = [k for k in known if not any(k in e.known for e in eqs)]
    if unused:
        raise EquationError(f"known value given for {', '.join(map(repr, unused))}, which is in none "
                            "of the equations")
    order, exprs, states, params, params_of = {}, {}, [], [], []
    for eq, tg in zip(eqs, targets):
        k = eq.order_in("t")
        order[tg] = k
        hi = _deriv_name(tg, ("t",) * k)
        try:
            expr = solved_for(eq, hi)
        except EquationError as exc:
            raise EquationError(f"'{eq.text}': {exc}") from None
        own = {tg} | {_deriv_name(tg, ("t",) * i) for i in range(1, k)}
        free = {str(s) for s in expr.free_symbols}
        mine = [p for p in eq.params if p not in targets]
        bad = sorted(free - own - set(targets) - set(mine) - {"t"})
        if bad:
            raise EquationError(f"'{eq.text}': {hi} depends on {', '.join(bad)}, which this solver "
                                "does not track")
        exprs[tg] = expr
        params_of.append(mine)
        for p in mine:
            if p not in params:
                params.append(p)
    for tg in targets:
        states += [(tg if i == 0 else _deriv_name(tg, ("t",) * i), tg, i) for i in range(order[tg])]
    allk = {}
    for e in eqs:
        allk.update(e.known)
    return System(list(texts), eqs, targets, order, states, params, params_of, allk, exprs, readings)


def _highest_code(sysd: System, j: int) -> str:
    tg = sysd.targets[j]
    expr = sysd.exprs[tg]
    used = {str(s) for s in expr.free_symbols}
    names = [s[0] for s in sysd.states if s[1] == tg] + [t for t in sysd.targets if t != tg]
    lines = [f"def _hi_{j}(t, V, P):",
             f'    """{tg}\'s highest derivative, from {sysd.texts[j]}"""']
    lines += _unpack_lines([n for n in names if n in used], "V")
    lines += _unpack_lines([p for p in sysd.params_of[j] if p in used], "P")
    lines.append(f"    return {numpy_code(_safe_expr(expr))}")
    return "\n".join(lines)


SYSTEM_HEADER = '''"""
equationnet <<VERSION>>  |  model: equation_fit (system)
Solves the system with a standard numerical solver (SciPy) and fits the constants by least
squares, each quantity's misfit divided by its noise level. No neural network.

Equations: <<EQUATIONS>>
Fits     : <<FITS>>
Data     : CSV with a header row and columns <<COLUMNS>>, one row per time
Run      : python this_file.py data.csv [points.csv]   (points: times to predict at)
Needs    : numpy, scipy
"""
import sys

import numpy as np

INDEP = ["t"]
TARGETS = <<TARGETS>>
ORDER = <<ORDER>>            # highest derivative of each target in its equation
STATE_INFO = <<STATES>>      # (state, target, derivative order)
PARAMS = <<PARAMS>>          # constants this script fits
PARAMS_OF = <<PARAMS_OF>>    # constants in each target's equation
RULES = <<RULES>>            # signs and ranges stated for constants

'''

SYSTEM_FOOTER = '''

def load_csv(path):
    """t and every target from a CSV with a header row; rows with a missing value left out."""
    import csv

    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.reader(fh) if any(c.strip() for c in r)]
    names = [h.strip() for h in rows[0]]
    need = INDEP + TARGETS
    missing = [n for n in need if n not in names]
    if missing:
        sys.exit(f"{path} has no column {', '.join(missing)}; this script needs {', '.join(need)}")
    idx = [names.index(n) for n in need]
    vals = []
    for r in rows[1:]:
        try:
            row = [float(r[j]) for j in idx]
        except ValueError:
            continue
        if np.all(np.isfinite(row)):
            vals.append(row)
    a = np.array(vals)
    return a[:, :1], a[:, 1:]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    X, Y = load_csv(sys.argv[1])
    state = train(X, Y)
    print("fitted:", ", ".join(f"{k}={v:.6g}+-{state['se'][k]:.2g}" for k, v in state["P"].items()))
    if len(sys.argv) > 2:
        import csv
        with open(sys.argv[2], newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh))
        t = np.array([[float(r[rows[0].index("t")])] for r in rows[1:]])
        for ti, p in zip(t[:, 0], predict(state, t)):
            print(ti, *p)
'''


def render_system(sysd: System, rules: dict | None = None) -> str:
    rules = dict(rules or {})
    head = (SYSTEM_HEADER.replace("<<VERSION>>", VERSION)
            .replace("<<EQUATIONS>>", sysd.text)
            .replace("<<FITS>>", "constants " + ", ".join(sysd.params) if sysd.params else "start values only")
            .replace("<<COLUMNS>>", ", ".join(["t"] + sysd.targets))
            .replace("<<TARGETS>>", repr(sysd.targets)).replace("<<ORDER>>", repr(sysd.order))
            .replace("<<STATES>>", repr(sysd.states)).replace("<<PARAMS>>", repr(sysd.params))
            .replace("<<PARAMS_OF>>", repr(sysd.params_of)).replace("<<RULES>>", repr(rules)))
    fns = "\n\n\n".join(_highest_code(sysd, j) for j in range(len(sysd.targets)))
    fns += f"\n\n\nHIGHEST = [{', '.join(f'_hi_{j}' for j in range(len(sysd.targets)))}]\n\n\n"
    return head + fns + CORE.read_text(encoding="utf-8") + SYSTEM_FOOTER


def _run(script: str, name: str) -> dict:
    ns: dict = {"__name__": f"equationnet_{name}"}
    exec(compile(script, f"<equationnet:{name}>", "exec"), ns)
    return ns


# ---- data ----------------------------------------------------------------------------

def noise_level(y) -> float:
    """Noise standard deviation from fourth-order differences (evenly spaced data)."""
    w = np.array([1.0, -4.0, 6.0, -4.0, 1.0]) / np.sqrt(70.0)
    return float(np.sqrt(np.mean(np.convolve(np.asarray(y, float), w, mode="valid") ** 2)))


def _load(data, texts, columns, known):
    from .fit import _Text, _columns_from
    cols = dict(_columns_from(data))
    notes, aliases = [], {}
    for c in list(cols):                       # "t (s)" -> t, said in the table
        m = re.fullmatch(r"\s*([A-Za-z]\w*)\s*[(\[][^)\]]*[)\]]\s*", c)
        if m and m.group(1) not in cols:
            cols[m.group(1)] = cols.pop(c)
            aliases[m.group(1)] = c
    for new, old in (columns or {}).items():
        check_name(new, "column")
        src = next((k for k, v in aliases.items() if v == old), old)
        if src not in cols:
            raise ValueError(f"columns: the data has no column {old!r} (columns: {', '.join(cols)})")
        cols[new] = cols.pop(src)
        aliases[new] = aliases.pop(src, old)
    sysd = parse_system(texts, [c for c in cols if c != "t"], known)
    tname = "t"
    if "t" not in cols:
        rising = [c for c, v in cols.items() if c not in sysd.targets and not isinstance(v, _Text)
                  and len(v) > 1 and np.all(np.diff(v[np.isfinite(v)]) > 0)]
        if len(rising) != 1:
            raise ValueError("the data has no column t; name the time column with columns={'t': ...}")
        tname = rising[0]
        notes.append(f"read '{aliases.get(tname, tname)}' as t (the only column that always increases).")
    need = [tname] + sysd.targets
    for c in need:
        if isinstance(cols[c], _Text):
            raise ValueError(str(cols[c]))
    left = [c for c in cols if c not in need]
    if left:
        notes.append(f"left out column{'s' if len(left) > 1 else ''} "
                     f"{', '.join(repr(aliases.get(c, c)) for c in left)}: in none of the equations.")
    t = np.asarray(cols[tname], float)
    Y = np.column_stack([np.asarray(cols[c], float) for c in sysd.targets])
    keep = np.isfinite(t) & np.all(np.isfinite(Y), axis=1)
    dropped = [int(i) + 1 for i in np.flatnonzero(~keep)]
    t, Y = t[keep], Y[keep]
    o = np.argsort(t, kind="stable")
    t, Y = t[o], Y[o]
    if len(t) < 8:
        raise ValueError(f"need at least 8 rows with every value present; got {len(t)}")
    if np.any(np.diff(t) == 0):
        raise ValueError("some times repeat; a system needs one row per time, every quantity "
                         "measured at that time")
    shown = {k: v for k, v in aliases.items() if k in need and k != v}
    if tname != "t":
        shown["t"] = aliases.get(tname, tname)
    if shown:
        notes.append("your columns, as the equations name them: " +
                     ", ".join(f"{k} = {v}" for k, v in shown.items()) + ".")
    return sysd, t, Y, dropped, notes, {k: v for k, v in aliases.items() if k != v}


# ---- candidates and the result ------------------------------------------------------

@dataclass
class SystemCandidate:
    name: str
    title: str
    uses_equation: bool
    targets: tuple
    sigma: tuple                                 # noise level per target, for noise units
    scripts: dict = field(default_factory=dict, repr=False)     # file name -> text
    status: str = "ok"
    holdout_rmse: float = float("nan")           # combined, noise units, mean over folds
    target_rmse: dict = field(default_factory=dict)              # per target, its own units
    train_rmse: float = float("nan")             # combined, noise units
    fold_rmse: list = field(default_factory=list)
    fold_errors: list = field(default_factory=list, repr=False)  # stacked held-out residuals, noise units
    params: dict = field(default_factory=dict)
    param_se: dict = field(default_factory=dict)
    seconds: float = 0.0
    parts: list = field(default_factory=list, repr=False)        # (namespace, state) per script
    yours: bool = False
    yardstick: bool = False

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def holdout_errors(self):
        return np.concatenate(self.fold_errors) if self.fold_errors else None

    @property
    def state(self):
        return self.parts[0][1] if self.parts and self.uses_equation else None

    def predict(self, t) -> np.ndarray:
        """Every target at times t: one column per target."""
        T = np.asarray(t, float).reshape(-1, 1)
        if self.uses_equation:
            ns, st = self.parts[0]
            return np.asarray(ns["predict"](st, T), float)
        return np.column_stack([np.asarray(ns["predict"](st, T), float).ravel() for ns, st in self.parts])


def _scaled(P, Y, sigma):
    return ((P - Y) / np.asarray(sigma)[None, :]).T.ravel()


@dataclass
class SystemResult:
    system: System
    split: str
    n_train: int
    n_holdout: int
    candidates: dict
    sigma: dict                     # noise level per target used to weigh and score
    sigma_how: str
    folds: int = 1
    pick: str = "simplest"
    dropped: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    shape: dict = field(default_factory=dict)       # target -> leftover-shape result
    local: dict = field(default_factory=dict)       # target -> localization result
    predict_at: np.ndarray | None = None            # times you asked for (result.predict(result.predict_at))
    aliases: dict = field(default_factory=dict)     # equation name -> your column
    _data: tuple | None = field(default=None, repr=False)

    # ranking, reusing the single-equation tie rules on the stacked residuals
    @property
    def ranked(self):
        ok = [c for c in self.candidates.values() if c.ok and np.isfinite(c.holdout_rmse)]
        return sorted(ok, key=lambda c: c.holdout_rmse)

    @property
    def answers(self):
        return self.ranked

    @property
    def tied(self):
        from .fit import _noise_bound, _noise_floor, _within_noise
        r = self.ranked
        if not r:
            return []
        e = r[0].holdout_errors
        if e is None:
            return r[:1]
        floor = _noise_floor(self.candidates.values(), len(e), _noise_bound(e))

        def at_floor(c):
            return floor is not None and float(np.mean(c.holdout_errors ** 2)) <= floor
        return r[:1] + [c for c in r[1:] if _within_noise(c, r[0]) or at_floor(c)]

    @property
    def best(self):
        if not self.ranked:
            raise RuntimeError("no model finished; see result.table()")
        if self.pick == "lowest":
            return self.ranked[0]
        return min(self.tied, key=lambda c: SIMPLEST_FIRST.index(c.name))

    def __getitem__(self, name):
        return self.candidates[name]

    @property
    def constants(self) -> dict:
        ef = self.candidates.get("equation_fit")
        if ef is None or not ef.ok:
            return {}
        return {k: (float(v), float(ef.param_se.get(k, float("nan")))) for k, v in ef.params.items()}

    def predict(self, t, model: str | None = None) -> dict:
        """Predictions of every quantity at times t: {"t": t, target: values, ...}, from the
        returned model (or the one named)."""
        c = self.candidates[model] if model else self.best
        t = np.atleast_1d(np.asarray(t, float))
        P = c.predict(t)
        return {"t": t, **{tg: P[:, j] for j, tg in enumerate(self.system.targets)}}

    def residuals(self) -> dict:
        """The classical fit's leftover error per quantity on every row: {"t": ...,
        target: {"data", "fit", "leftover"}}."""
        ef = self.candidates.get("equation_fit")
        if ef is None or not ef.ok:
            raise RuntimeError("the classical fit did not run, so there are no residuals to show")
        t, Y = self._data
        P = ef.predict(t)
        return {"t": t, **{tg: {"data": Y[:, j], "fit": P[:, j], "leftover": Y[:, j] - P[:, j]}
                           for j, tg in enumerate(self.system.targets)}}

    # checks
    def _held_out(self):
        ef = self.candidates.get("equation_fit")
        r = self.ranked
        if ef is None or not ef.ok:
            return {"ran": False, "warned": False, "why_not": "the classical fit did not run"}
        e = ef.holdout_errors
        if e is not None and len(e) < INCOMPLETE_MIN_POINTS:
            return {"ran": False, "warned": False, "why_not": f"fewer than {INCOMPLETE_MIN_POINTS} held-out points"}
        low = r[0]
        ratio = ef.holdout_rmse / low.holdout_rmse if low.holdout_rmse > 0 else float("inf")
        tied = ef in self.tied
        warned = ef is not low and not tied and ratio >= INCOMPLETE_RATIO
        return {"ran": True, "warned": bool(warned), "ratio": float(ratio), "tied": tied,
                "lowest": low.title, "line": INCOMPLETE_RATIO}

    def checks(self) -> dict:
        """{"held_out": ..., "leftover_shape": {target: ...}, "which_equation": {target: ...}}:
        "ran", "warned" and either the numbers or "why_not"."""
        m = len(self.system.targets)
        sh = {}
        for tg in self.system.targets:
            s = self.shape.get(tg, {"status": "not run"})
            sh[tg] = ({"ran": True, "warned": s["p"] < SHAPE_ALPHA / m, "ratio": s["ratio"], "p": s["p"],
                       "alpha": SHAPE_ALPHA / m} if s.get("status") == "ok" else
                      {"ran": False, "warned": False, "why_not": s["status"].removeprefix("not run: ")})
        lo = {}
        for tg in self.system.targets:
            s = self.local.get(tg, {"status": "not run"})
            lo[tg] = ({"ran": True, "warned": s["p"] < SHAPE_ALPHA / m, "ratio": s["ratio"], "p": s["p"],
                       "alpha": SHAPE_ALPHA / m} if s.get("status") == "ok" else
                      {"ran": False, "warned": False, "why_not": s["status"].removeprefix("not run: ")})
        return {"held_out": self._held_out(), "leftover_shape": sh, "which_equation": lo}

    def named(self) -> list:
        """The equations the localization check names (by target)."""
        return [tg for tg, v in self.checks()["which_equation"].items() if v["warned"]]

    def summary(self) -> str:
        if not self.ranked:
            return "verdict:   no model finished; the table says why for each."
        ck = self.checks()
        ef = self.candidates.get("equation_fit")
        pad = "\n           "
        lines = []
        shape_w = [tg for tg, v in ck["leftover_shape"].items() if v["warned"]]
        held_w = ck["held_out"]["warned"]
        names = self.named()
        if ef is None or not ef.ok:
            why = "it was left out of models" if ef is None else ef.status
            lines.append(f"verdict:   your equations were not checked: the classical fit did not run ({why}).")
        elif held_w or shape_w:
            said = (["held-out error"] if held_w else []) + \
                   ([f"leftover shape in {', '.join(shape_w)}"] if shape_w else [])
            where = (f" The equation{'s' if len(names) > 1 else ''} for {', '.join(names)} "
                     f"{'look' if len(names) > 1 else 'looks'} incomplete: fitted alone, with the other "
                     f"quantities as measured, {'they leave' if len(names) > 1 else 'it leaves'} shaped "
                     "leftover error and the others do not." if names else
                     " Fitted one at a time, no single equation shows it.")
            lines.append(f"verdict:   your system, as written, looks incomplete for this data "
                         f"({'; '.join(said)}).{pad}{where.strip()}")
        else:
            h = ck["held_out"]
            head = ("the held-out check did not run (" + h["why_not"] + ")" if not h["ran"] else
                    "the classical fit is within the noise of the lowest held-out error" if h["tied"] else
                    f"the classical fit's held-out error is {h['ratio']:.2g} times the lowest, under "
                    f"the {INCOMPLETE_RATIO:g}x line")
            ran = [tg for tg, v in ck["leftover_shape"].items() if v["ran"]]
            head += (f", and its leftover error looks like noise in {', '.join(ran)}" if ran else
                     "; the leftover-shape check did not run")
            lines.append(f"verdict:   no sign your system is wrong: {head}.{pad}Not proof it is complete: "
                         "a small missing term can hide in the noise.")
        dom = [c for c in self.ranked if not c.uses_equation]
        if ef is not None and ef.ok and dom:
            n = dom[0]
            tied = {c.name for c in self.tied}
            if ef.name in tied and n.name in tied:
                lines.append(f"           Against no equations: the data cannot tell whether they help "
                             f"(tied with {n.title} on the held-out points).")
            elif ef.holdout_rmse < n.holdout_rmse:
                lines.append(f"           Against no equations: they help; the best data-only model "
                             f"({n.title}) is off by {n.holdout_rmse / ef.holdout_rmse:.2g} times as much.")
            else:
                lines.append(f"           Against no equations: data-only models predict the held-out "
                             f"points better ({n.title}: {ef.holdout_rmse / n.holdout_rmse:.2g} times smaller).")
        consts = self.constants
        if consts:
            from .fit import _with_se
            vals = ", ".join(_with_se(k, v, se if np.isfinite(se) or se == float("inf") else None)
                             for k, (v, se) in consts.items())
            loose = self._loose()
            tag = ("mean little while the system looks incomplete, however small the +-" if
                   (held_w or shape_w) else
                   f"not pinned down: {', '.join(loose)}" if loose else
                   "+- is one standard error, if the equations are exactly right")
            lines.append(f"constants: {vals}  [{tag}]")
        b = self.best
        why = "the lowest held-out error" if b is self.ranked[0] else \
            "tied with the lowest error and the one the equations constrain most"
        use = "" if b.uses_equation else ", for predictions; it does not use your equations"
        lines.append(f"returned:  {b.title} (result.best): {why}{use}.")
        return "\n".join(lines)

    def _loose(self):
        out = []
        for k, (v, se) in self.constants.items():
            if not np.isfinite(se) or abs(v) <= 2 * se or se > 0.5 * abs(v):
                out.append(k)
        return out

    def table(self) -> str:
        s = self.system
        lines = [f"equations: {s.texts[0]}"] + [f"           {x}" for x in s.texts[1:]]
        lines.append(f"           {s.describe()}")
        lines.append(f"split: {self.split}, {self.n_train} times to train, {self.n_holdout} held out"
                     if self.folds == 1 else f"split: {self.split}, {self.folds} folds; errors are the mean over folds")
        lines.append(f"noise levels: " + ", ".join(f"{tg} {v:.3g}" for tg, v in self.sigma.items()) +
                     f" ({self.sigma_how})")
        if self.dropped:
            shown = ", ".join(map(str, self.dropped[:10])) + (", ..." if len(self.dropped) > 10 else "")
            lines.append(f"left out: {len(self.dropped)} row(s) with a missing value (data rows {shown})")
        lines.append("")
        per = "  ".join(f"{tg:>9}" for tg in s.targets)
        head = f"{'rank':<5}{'model':<30}{'held-out':>9}  {per}{'time':>8}   fitted"
        lines += [head, "-" * len(head)]
        rank = {c.name: i + 1 for i, c in enumerate(self.ranked)}
        tied = {c.name for c in self.tied} if len(self.tied) > 1 else set()
        from .fit import _with_se
        for c in self.ranked + [c for c in self.candidates.values() if c.name not in rank]:
            if c.name in rank:
                fitted = ", ".join(_with_se(k, v, c.param_se.get(k)) for k, v in c.params.items()) or "-"
                pt = "  ".join(f"{c.target_rmse.get(tg, float('nan')):>9.4g}" for tg in s.targets)
                lines.append(f"{rank[c.name]:<3}{'=' if c.name in tied else ' '} {c.title:<30}"
                             f"{c.holdout_rmse:>9.3g}  {pt}{c.seconds:>7.1f}s   {fitted}")
            else:
                lines.append(f"{'-':<5}{c.title:<30}   {c.status}")
        lines += ["", "held-out: RMS error on data the models never saw, all quantities together, in "
                  "noise units (1 = the noise); then each quantity's in its own units."]
        if tied:
            lines.append(f"=     {len(tied)} models are within the noise of the lowest error, so the data "
                         "cannot tell them apart.")
        lines += [f"note: {n}" for n in self.notes]
        ck = self.checks()
        h = ck["held_out"]
        if h["ran"] and h["warned"]:
            lines.append(f"system may be incomplete: the classical fit's held-out error is {h['ratio']:.3g} "
                         f"times that of {h['lowest']}, beyond the noise. Either the equations leave "
                         "something out, or the classical fit did not find its best constants.")
        for tg, v in ck["leftover_shape"].items():
            if v["ran"]:
                word = "has a shape independent noise does not" if v["warned"] else "looks like noise"
                lines.append(f"leftover shape ({tg}): residual ratio {v['ratio']:.3g}, p = {v['p']:.2g} "
                             f"(alpha {v['alpha']:.2g}): {word}.")
            else:
                lines.append(f"leftover shape ({tg}): not run: {v['why_not']}.")
        we = ck["which_equation"]
        why = {v.get("why_not") for v in we.values()}
        if not any(v["ran"] for v in we.values()) and len(why) == 1:
            lines.append(f"which equation (each fitted alone, the others as measured): not run: "
                         f"{why.pop()}.")
            we = {}
        for tg, v in we.items():
            if v["ran"]:
                word = ("shaped leftover error: this equation looks incomplete" if v["warned"] else
                        "looks like noise")
                lines.append(f"fitted alone ({tg}'s equation, others as measured): residual ratio "
                             f"{v['ratio']:.3g}, p = {v['p']:.2g}: {word}.")
            else:
                lines.append(f"fitted alone ({tg}'s equation): not run: {v['why_not']}.")
        if self.constants:
            lines.append("+-: one standard error, if the equations are exactly right (each quantity "
                         "weighted by its own leftover error).")
        if self.predict_at is not None and self.ranked:
            pr = self.predict(self.predict_at)
            lines.append(f"predictions of {self.best.title} at predict_at (result.predict(result.predict_at)):")
            for i in range(min(10, len(self.predict_at))):
                lines.append("  t = " + f"{pr['t'][i]:g}: " +
                             ", ".join(f"{tg} {pr[tg][i]:.6g}" for tg in self.system.targets))
            if len(self.predict_at) > 10:
                lines.append(f"  (first 10 of {len(self.predict_at)})")
        for k in self._loose():
            v, se = self.constants[k]
            lines.append(f"not pinned down: {k} = {v:.4g} +- {se:.2g}. If you know it, pass known={{'{k}': ...}}.")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary() + "\n\n" + self.table()

    def _repr_html_(self) -> str:
        import html
        return "<pre>" + html.escape(repr(self)) + "</pre>"

    def save_scripts(self, folder) -> list:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        out = []
        for c in self.candidates.values():
            for fname, text in c.scripts.items():
                p = folder / fname
                p.write_text(text, encoding="utf-8")
                out.append(p)
        return out


# ---- the fit -------------------------------------------------------------------------

def _shape(res):
    from .fit import SHAPE_BUDGET, SHAPE_MIN_POINTS, SHAPE_PERMUTATIONS, residual_ratio
    n = len(res)
    if n < SHAPE_MIN_POINTS:
        return {"status": f"not run: {n} points; it needs at least {SHAPE_MIN_POINTS}"}
    if not np.all(np.isfinite(res)):
        return {"status": "not run: the fit predicts NaN or infinite values at some points"}
    if not np.any(np.diff(res)):
        return {"status": "not run: the fit passes through every point"}
    b = SHAPE_PERMUTATIONS if n * SHAPE_PERMUTATIONS <= SHAPE_BUDGET else max(999, int(SHAPE_BUDGET // n))
    r, p = residual_ratio(res, b)
    return {"status": "ok", "ratio": r, "p": p, "n": n}


def fit_system(texts, data, known=None, rules=None, models="all", split="random", holdout=0.2,
               seed=0, cv=1, config=None, pick="simplest", verbose=True, columns=None,
               noise=None, predict_at=None) -> SystemResult:
    from .fit import _folds, _n_folds, _split
    if pick not in ("simplest", "lowest"):
        raise ValueError('pick must be "simplest" or "lowest"')
    if not isinstance(holdout, (int, float)) or not 0 < holdout < 1:
        raise ValueError(f"holdout is the share of points held out: a number between 0 and 1, not {holdout!r}")
    want = []
    for m in ([models] if isinstance(models, str) else list(models)):
        if not isinstance(m, str):
            raise ValueError("models of your own are not supported for systems in this version")
        for n in (SYSTEM_MODELS if m == "all" else [m]):
            if n not in MODELS:
                raise ValueError(f"unknown model {n!r}; models: {', '.join(MODELS)}")
            if n not in want:
                want.append(n)
    for m in (config or {}):
        if m not in MODELS:
            raise ValueError(f"config names unknown model {m!r}; models: {', '.join(MODELS)}")
    sysd, t, Y, dropped, notes, aliases = _load(data, list(texts), columns, known)
    at = None
    if predict_at is not None:
        from .fit import _as_points
        pts, extra = _as_points(predict_at, ["t"], with_extra=True, aliases=aliases)
        at = pts[:, 0]
        if extra:
            notes.append(f"predict_at column(s) {', '.join(extra)} ignored: only t is used.")
    notes = [f"read {r}." for r in sysd.readings] + notes
    targets = sysd.targets
    n = len(t)
    # evenly spaced to 0.1%: times written to 6 significant figures in a CSV still count
    even = bool(np.allclose(np.diff(t), np.median(np.diff(t)), rtol=1e-3, atol=0))
    if noise is not None:
        if not isinstance(noise, dict) or set(noise) != set(targets):
            raise ValueError(f"noise: give a noise level for each quantity, e.g. "
                             f"{{{', '.join(repr(tg) + ': ...' for tg in targets)}}}")
        sigma = {tg: float(noise[tg]) for tg in targets}
        if any(not np.isfinite(v) or v <= 0 for v in sigma.values()):
            raise ValueError("noise levels must be positive numbers")
        how = "as you gave them"
    elif n >= MIN_NOISE_ROWS and even:
        sigma = {tg: noise_level(Y[:, j]) for j, tg in enumerate(targets)}
        how = "estimated from differences between neighboring points, all rows, before the split"
        for tg in targets:
            if sigma[tg] <= 0:
                sigma[tg] = float(np.std(Y[:, targets.index(tg)])) or 1.0
    else:
        sigma = {tg: (float(np.std(Y[:, j])) or 1.0) for j, tg in enumerate(targets)}
        why = f"{n} rows, under {MIN_NOISE_ROWS}" if n < MIN_NOISE_ROWS else "uneven times"
        how = "each quantity's spread"
        notes.append(f"the weighting of the quantities is rough ({why}): each is scaled by its spread, "
                     "not its noise. Give noise={...} if you know the noise levels.")
    sig = [sigma[tg] for tg in targets]
    if rules:
        bad = [k for k in rules if k not in sysd.params]
        if bad:
            raise ValueError(f"rules name {', '.join(map(repr, bad))}, which {'is' if len(bad) == 1 else 'are'} "
                             "not a constant to fit")
    X = t.reshape(-1, 1)
    k = _n_folds(cv, split, n)
    if k == 1:
        folds = [_split(X, t, ["t"], split, holdout, seed, time="t")]
        final = folds[0][0]
    else:
        folds = _folds(X, t, ["t"], split, holdout, seed, k, time="t")
        final = np.ones(n, bool)
    out = {}
    order = [m for m in ["poly", "spline", "equation_fit", "nn", "pinn", "poly_physics"] if m in want]
    for name in order:
        spec = MODELS[name]
        out[name] = SystemCandidate(name, spec.title, spec.uses_equation, tuple(targets), tuple(sig))
    # held-out points the equations cannot be solved back to (before a fold's first training
    # time; some equations settle forwards and blow up backwards) are left out of every
    # model's score, so all models are scored on the same points: the equation fit runs first
    skip = [np.zeros(int(te.sum()), bool) for _, te in folds]
    for name in sorted(order, key=lambda m: m != "equation_fit"):
        spec = MODELS[name]
        c = out[name]
        if name in NOT_FOR_SYSTEMS:
            c.status = f"not applicable: {NOT_FOR_SYSTEMS[name]}"
            if verbose:
                print(f"  {spec.title:<34} {c.status}")
            continue
        try:
            if name == "equation_fit":
                if config and config.get(name):
                    raise ValueError("the classical system fit has no settings yet")
                c.scripts = {"equation_fit.py": render_system(sysd, rules)}
            else:
                for tg in targets:
                    dummy = parse_equation(f"{tg}_t = 0", target=tg, indep=["t"])
                    txt = render(dummy, name, (config or {}).get(name))
                    txt = txt.replace(f"Equation : {tg}_t = 0", f"Equations: {sysd.text}\n"
                                      f"Target   : {tg} (one script per quantity)")
                    c.scripts[f"{name}_{tg}.py"] = txt
        except NotApplicable as exc:
            c.status = f"not applicable: {exc}"
            continue
        t0 = time.perf_counter()
        try:
            per_t = {tg: [] for tg in targets}
            for tr, te in folds + ([(final, ~final)] if k > 1 else []):
                parts = []
                if name == "equation_fit":
                    ns = _run(c.scripts["equation_fit.py"], "equation_fit_system")
                    st = ns["train"](X[tr], Y[tr], seed=seed, sigma=sig)
                    parts.append((ns, st))
                else:
                    for tg in targets:
                        ns = _run(c.scripts[f"{name}_{tg}.py"], f"{name}_{tg}")
                        st = ns["train"](X[tr], Y[tr, targets.index(tg)], seed=seed)
                        parts.append((ns, st))
                c.parts = parts
                if len(c.fold_rmse) < k:
                    i = len(c.fold_rmse)
                    P = c.predict(t[te])
                    if name == "equation_fit":
                        skip[i] = ~np.all(np.isfinite(P), axis=1) & (t[te] < t[tr].min())
                    use = ~skip[i]
                    P, Yte = P[use], Y[te][use]
                    r = _scaled(P, Yte, sig)
                    c.fold_errors.append(r)
                    c.fold_rmse.append(float(np.sqrt(np.mean(r ** 2))))
                    for j, tg in enumerate(targets):
                        per_t[tg].append(float(np.sqrt(np.mean((P[:, j] - Yte[:, j]) ** 2))))
            Ptr = c.predict(t[final])
            c.train_rmse = float(np.sqrt(np.mean(_scaled(Ptr, Y[final], sig) ** 2)))
            c.holdout_rmse = float(np.mean(c.fold_rmse))
            c.target_rmse = {tg: float(np.mean(v)) for tg, v in per_t.items()}
            if name == "equation_fit":
                c.params = dict(c.parts[0][0]["fitted_params"](c.parts[0][1]))
                c.param_se = dict(c.parts[0][0]["uncertainty"](c.parts[0][1]))
            if not np.isfinite(c.holdout_rmse):
                c.status = "failed: predicts NaN or infinite values on held-out points"
        except Exception as exc:
            c.status = f"failed: {type(exc).__name__}: {exc}"
            if verbose and verbose > 1:
                traceback.print_exc()
        c.seconds = time.perf_counter() - t0
        if verbose:
            msg = f"{c.holdout_rmse:.4g}" if c.ok else c.status
            print(f"  {spec.title:<34} {msg}  ({c.seconds:.1f}s)")
    shape, local = {}, {}
    ef = out.get("equation_fit")
    m = len(targets)
    if ef is not None and ef.ok:
        P = ef.predict(t)
        # rows the equations cannot be solved back to are left out here too
        reach = np.all(np.isfinite(P), axis=1) | (t >= t[final].min())
        for j, tg in enumerate(targets):
            shape[tg] = _shape(Y[reach, j] - P[reach, j])
    else:
        why = "the classical fit did not run" if ef is None else "the classical fit failed"
        shape = {tg: {"status": f"not run: {why}"} for tg in targets}
    tmp = SystemResult(sysd, split, int(final.sum()), 0, out, sigma, how, folds=k, pick=pick, shape=shape)
    flagged = ef is not None and ef.ok and (tmp._held_out()["warned"] or any(
        v["warned"] for v in tmp.checks()["leftover_shape"].values()))
    if ef is not None and ef.ok and not flagged:
        local = {tg: {"status": "not run: the system checks found nothing to place"} for tg in targets}
    elif flagged:
        ns = ef.parts[0][0]
        for j, tg in enumerate(targets):
            if n < MIN_NOISE_ROWS:
                local[tg] = {"status": f"not run: {n} points; it needs at least {MIN_NOISE_ROWS}"}
                continue
            try:
                curve = ns["solo"](X[final], Y[final], tg, sig, seed)
                cv_ = curve(t)
                ok_ = np.isfinite(cv_) | (t >= t[final].min())
                local[tg] = _shape(Y[ok_, j] - cv_[ok_])
            except Exception as exc:
                local[tg] = {"status": f"not run: the fit of this equation alone failed ({type(exc).__name__})"}
    else:
        why = "the classical fit did not run" if ef is None else "the classical fit failed"
        local = {tg: {"status": f"not run: {why}"} for tg in targets}
    n_skip = int(sum(x.sum() for x in skip))
    if n_skip and ef is not None and ef.ok:
        when = sorted({float(v) for (_, te), x in zip(folds, skip) for v in t[te][x]})
        notes.append(f"{n_skip} held-out point{'s' if n_skip > 1 else ''} before the first training time "
                     f"(t={', '.join(f'{v:.6g}' for v in when[:5])}{', ...' if len(when) > 5 else ''}) "
                     f"{'were' if n_skip > 1 else 'was'} left out of every model's score: the equations "
                     f"could not be solved back to {'them' if n_skip > 1 else 'it'}.")
    if at is not None and ef is not None and ef.ok:
        bad = ~np.all(np.isfinite(ef.predict(at)), axis=1)
        if bad.any():
            early = bad & (at < t.min())
            why = (f", all before the first data time t={t.min():.6g}: these equations could not be "
                   "solved back that far" if early.sum() == bad.sum() else "")
            notes.append(f"the equations give no prediction (NaN) at {int(bad.sum())} of your "
                         f"predict_at times{why}.")
    n_test = int(round(np.mean([te.sum() for _, te in folds])))
    return SystemResult(sysd, split, int(final.sum()), n_test, out, sigma, how, folds=k, pick=pick,
                        dropped=dropped, notes=notes, shape=shape, local=local, predict_at=at,
                        aliases=aliases, _data=(t, Y))
