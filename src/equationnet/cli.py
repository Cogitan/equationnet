"""Command line:

    equationnet                      (no arguments: a guided session, see guide.py)
    equationnet start                (the same)
    equationnet fit "u_tt + c*u_t + k*u = 0" data.csv [--split forecast] [--out scripts/]
    equationnet fit "u' = -k*(u - Ta)" coffee.csv --columns t=time_s u=temp_C
    equationnet fit "R' = a*R - b*R*F" "F' = c*R*F - d*F" counts.csv     (a system)
    equationnet script "u_t = D*u_xx" --model pinn > train_pinn.py
    equationnet models
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from .fit import fit, generate
from .models import MODELS, VERSION, NotApplicable
from .parse import EquationError


def _known(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, eq, v = it.partition("=")
        try:
            out[k.strip()] = float(v)
        except ValueError:
            raise ValueError(f"--known takes NAME=NUMBER, e.g. k=4.0; got {it!r}") from None
        if not eq:
            raise ValueError(f"--known takes NAME=NUMBER, e.g. k=4.0; got {it!r}")
    return out


def _columns(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        k, eq, v = it.partition("=")
        if not eq or not k.strip() or not v.strip():
            raise ValueError(f"--columns takes NAME=COLUMN, e.g. t=time_s u=temp_C; got {it!r}")
        out[k.strip()] = v.strip()
    return out


def cli_words(text: str) -> str:
    """Python advice in messages, put in command-line terms."""
    text = re.sub(r"pass known=\{'(\w+)': \.\.\.\}", r"pass --known \1=VALUE", text)
    text = re.sub(r"columns=\{'(\w+)': '([^']+)'\}", r"--columns \1=\2", text)
    text = re.sub(r"columns=\{'(\w+)': \.\.\.\}", r"--columns \1=COLUMN", text)
    text = re.sub(r"target='([^']+)'", r"--target \1", text)
    text = text.replace('pick="lowest"', "--pick lowest")
    text = text.replace("plot result.residuals()", "write them with --residuals FILE and plot them")
    text = text.replace("result.learned() gives it on a grid", "--learned FILE writes it on a grid")
    text = text.replace("returned:  ", "returned:  ").replace(" (result.best)", "")
    return text


def _cv(text: str):
    if text == "auto":
        return "auto"
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"--cv takes 'auto' or a whole number of folds, not {text!r}") from None


_MANY = {"--known": lambda x: re.fullmatch(r"[A-Za-z]\w*=[^\s=*/^'()]*", x),
         "--columns": lambda x: re.fullmatch(r"[A-Za-z][A-Za-z0-9]*=[^=*/^']+", x),
         "--noise": lambda x: re.fullmatch(r"[A-Za-z]\w*=[^\s=*/^'()]*", x),
         "--models": lambda x: x in MODELS or x == "all"}
_ONE = {"--target", "--residuals", "--learned", "--split", "--holdout", "--seed", "--cv", "--predict-at",
        "--pick", "--out"}


def _equation_and_data_first(argv):
    """Options that take several values (--known k=1 c=2) swallow whatever follows them,
    so `fit --known k=1 "eq" data.csv` used to lose the equation and the data. Values are
    recognized by their shape (NAME=VALUE, a model name); anything else is the equation
    or the data, moved to the front."""
    pos, opts, i = [], [], 1
    while i < len(argv):
        x = argv[i]
        if x.startswith("--") and "=" not in x and x in _MANY:
            opts.append(x)
            i += 1
            while i < len(argv) and not argv[i].startswith("--") and _MANY[x](argv[i]):
                opts.append(argv[i])
                i += 1
            continue
        if x.startswith("--") and "=" not in x and x in _ONE:
            opts.extend(argv[i:i + 2])
            i += 2
            continue
        (opts if x.startswith("--") else pos).append(x)
        i += 1
    return [argv[0], *pos, *opts]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv == ["start"]:
        from .guide import run
        return run()
    p = argparse.ArgumentParser(
        prog="equationnet",
        description="Is your equation better than no equation? Type equationnet with no arguments "
                    "for a guided session, or use the commands below.")
    p.add_argument("--version", action="version", version=f"equationnet {VERSION}")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("start", help="a guided session: questions instead of options (same as no arguments)")

    f = sub.add_parser("fit", help="train every model on your data and rank them")
    f.add_argument("equation", nargs="+",
                   help="the equation, in quotes; two to four quoted equations make a system")
    f.add_argument("data", help="CSV with one column per variable and one for the target")
    f.add_argument("--noise", nargs="*", metavar="NAME=VALUE",
                   help="systems: the noise level of each measured quantity (default: estimated)")
    f.add_argument("--target", default="u", help="the measured column (default u)")
    f.add_argument("--columns", nargs="*", metavar="NAME=COLUMN",
                   help="your column names for the equation's, e.g. --columns t=time_s u=temp_C "
                        "to write u' = -k*(u - Ta) whatever the CSV header says")
    f.add_argument("--residuals", metavar="FILE",
                   help="write the classical fit's leftover error (data minus its curve) to a CSV, "
                        "to plot against the variable")
    f.add_argument("--learned", metavar="FILE",
                   help="write the unknown function the fit learned (f in u_t = f(u)) to a CSV")
    f.add_argument("--known", nargs="*", metavar="NAME=VALUE", help="constants you already know")
    f.add_argument("--models", nargs="*", choices=list(MODELS), help="default: all")
    f.add_argument("--split", choices=["random", "forecast"], default="random")
    f.add_argument("--holdout", type=float, default=0.2)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--cv", default="1",
                   help="1 = one held-out split (default); k = k-fold cross-validation; 'auto' = only under 50 points")
    f.add_argument("--predict-at", help="CSV of locations you want predictions at (e.g. future times)")
    f.add_argument("--pick", choices=["simplest", "lowest"], default="simplest",
                   help="simplest (default): among models tied within the noise, the one the "
                        "equation constrains most; lowest: the lowest held-out error")
    f.add_argument("--out", help="folder to write every model's script into")

    s = sub.add_parser("script", help="print the training script for one model (no data needed)")
    s.add_argument("equation")
    s.add_argument("--model", choices=list(MODELS), default="pinn")
    s.add_argument("--target", default="u")
    s.add_argument("--vars", nargs="*", help="independent variables, in CSV column order")
    s.add_argument("--known", nargs="*", metavar="NAME=VALUE")

    sub.add_parser("models", help="list the models")

    if len(argv) >= 2 and argv[0] == "fit" and not {"-h", "--help"} & set(argv):
        argv = _equation_and_data_first(argv)
        pos = []
        for x in argv[1:]:          # the positionals: everything before the first option
            if x.startswith("--"):
                break
            pos.append(x)
        if pos and pos[0].lower().endswith((".csv", ".txt", ".tsv")):
            print("problem: the equation comes first, then the data file, e.g. "
                  "equationnet fit \"u_t = -k*u\" data.csv", file=sys.stderr)
            return 2
        system = len(pos) > 2 and all("=" in x for x in pos[:-1])
        if len(pos) > 2 and not system:
            print("problem: put the equation in quotes, so the terminal passes it as one piece: "
                  "equationnet fit \"u_t = -k*u\" data.csv", file=sys.stderr)
            return 2
    a = p.parse_args(argv)
    import warnings
    warnings.formatwarning = lambda msg, *rest, **kw: f"warning: {msg}\n"
    try:
        if a.cmd == "models":
            for m in MODELS.values():
                print(f"{m.name:<14}{m.title}\n{'':<14}" + m.doc.replace("\n", "\n" + " " * 14))
            return 0
        if a.cmd == "script":
            print(generate(a.equation, a.model, target=a.target, indep=a.vars, known=_known(a.known)))
            return 0
        if a.out and Path(a.out).exists() and not Path(a.out).is_dir():
            raise ValueError(f"--out {a.out} is a file; --out names a folder for the scripts")
        at = a.predict_at
        if at is not None and not Path(at).exists():
            try:
                at = [float(v) for v in re.split(r"[,\s]+", at.strip()) if v]
            except ValueError:
                raise ValueError(f"--predict-at: no file {at!r}, and it is not numbers. Give a CSV "
                                 "with a column for each variable, or values of the variable such "
                                 "as 7 or 7,8,9") from None
            if not at:
                raise ValueError("--predict-at is empty")
        if a.residuals and a.models and "equation_fit" not in a.models:
            raise ValueError("--residuals writes the classical fit's leftover error; add "
                             "equation_fit to --models")
        if len(a.equation) > 1:
            return _fit_system(a, at)
        if a.noise:
            raise ValueError("--noise is for systems of equations (several quoted equations)")
        res = fit(a.equation[0], a.data, target=a.target, known=_known(a.known),
                  models=a.models or "all", split=a.split, holdout=a.holdout, seed=a.seed,
                  cv=_cv(a.cv), predict_at=at, pick=a.pick, columns=_columns(a.columns))
        print()
        print(cli_words(res.summary()))
        print()
        print(cli_words(res.table()))
        if a.residuals:
            import numpy as np
            try:
                r = res.residuals()
            except RuntimeError as exc:
                print(f"\nproblem: --residuals: {exc}", file=sys.stderr)
                return 2
            np.savetxt(a.residuals, np.column_stack(list(r.values())), delimiter=",",
                       header=",".join(r), comments="")
            print(f"\nleftover error of the classical fit written to {a.residuals} "
                  f"(columns: {', '.join(r)})")
        if a.learned:
            import numpy as np
            try:
                d = res.learned()
            except (RuntimeError, ValueError) as exc:
                print(f"\nproblem: --learned: {exc}", file=sys.stderr)
                return 2
            cols = [k for k in d if k != "model"]
            np.savetxt(a.learned, np.column_stack([d[k] for k in cols]), delimiter=",",
                       header=",".join(cols), comments="")
            print(f"\n{cols[1]} learned by {d['model']} written to {a.learned} (columns: {', '.join(cols)})")
        if at is not None:
            import numpy as np

            from .fit import _as_points
            renamed = next((c.aliases for c in res.candidates.values() if c.aliases), None)
            pts = _as_points(at, res.equation.indep, aliases=renamed)
            pred = res.best.predict(pts)
            if isinstance(at, list):
                print(f"\npredictions of {res.best.title}:")
            else:
                out = Path(at).with_name(Path(at).stem + f"_{res.best.name}_pred.csv")
                np.savetxt(out, np.column_stack([pts, pred]), delimiter=",",
                           header=",".join(res.equation.indep + ["prediction"]), comments="")
                print(f"\npredictions of {res.best.title} at {at} written to {out}")
            rows = list(zip(pts, pred))
            shown = rows if isinstance(at, list) else rows[:20]
            for row, p in shown:
                print("  " + ", ".join(f"{v:g}" for v in row) + f"  ->  {p:.6g}")
            if len(shown) < len(rows):
                print(f"  (first {len(shown)} of {len(rows)}; all are in the file)")
        if a.out:
            paths = res.save_scripts(a.out)
            print(f"\nscripts written: {', '.join(str(x) for x in paths)}")
            renamed = next((c.aliases for c in res.candidates.values() if c.aliases), None)
            if renamed and res._data is not None:
                import numpy as np
                X, y = res._data
                copy = Path(a.out) / "data_for_scripts.csv"
                np.savetxt(copy, np.column_stack([X, y]), delimiter=",", comments="",
                           header=",".join(res.equation.indep + [res.equation.target]))
                print(f"the scripts read columns {', '.join(res.equation.indep + [res.equation.target])}; "
                      f"your data with those names: {copy}")
        return 0
    except EquationError as exc:
        print(f"equation problem: {cli_words(str(exc))}", file=sys.stderr)
        return 2
    except (ValueError, OSError, NotApplicable) as exc:   # input problems: say it in words
        print(f"problem: {cli_words(str(exc))}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        return 130


def _fit_system(a, at) -> int:
    """equationnet fit with two to four equations: a system."""
    if a.target != "u":
        raise ValueError("--target is for one equation; in a system each equation's target is "
                         "the quantity whose derivative it gives")
    if a.learned:
        raise ValueError("--learned is for unknown functions, which systems do not have in this version")
    noise = None
    if a.noise:
        noise = {}
        for it in a.noise:
            k, eq, v = it.partition("=")
            try:
                noise[k.strip()] = float(v)
            except ValueError:
                raise ValueError(f"--noise takes NAME=NUMBER, e.g. R=0.5; got {it!r}") from None
    res = fit(a.equation, a.data, known=_known(a.known), models=a.models or "all", split=a.split,
              holdout=a.holdout, seed=a.seed, cv=_cv(a.cv), predict_at=at, pick=a.pick,
              columns=_columns(a.columns), noise=noise)
    print()
    print(cli_words(res.summary()))
    print()
    print(cli_words(res.table()))
    if a.residuals:
        import numpy as np
        try:
            r = res.residuals()
        except RuntimeError as exc:
            print(f"\nproblem: --residuals: {exc}", file=sys.stderr)
            return 2
        cols, names = [r["t"]], ["t"]
        for tg in res.system.targets:
            for part in ("data", "fit", "leftover"):
                cols.append(r[tg][part])
                names.append(f"{tg}_{part}")
        np.savetxt(a.residuals, np.column_stack(cols), delimiter=",", header=",".join(names), comments="")
        print(f"\nleftover error of the classical fit written to {a.residuals} (columns: {', '.join(names)})")
    if at is not None and not isinstance(at, list):
        import numpy as np
        pr = res.predict(res.predict_at)
        out = Path(at).with_name(Path(at).stem + f"_{res.best.name}_pred.csv")
        np.savetxt(out, np.column_stack([pr[k] for k in pr]), delimiter=",", header=",".join(pr), comments="")
        print(f"\npredictions of {res.best.title} at {at} written to {out}")
    if a.out:
        paths = res.save_scripts(a.out)
        print(f"\nscripts written: {', '.join(str(x) for x in paths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
