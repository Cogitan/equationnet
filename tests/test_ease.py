"""Ease of use (four first-time-user reviews, 2026-12-13): the verdict, numbers in code, column names,
notation variants read and said, messages for common slips. No score, tie or pick changes."""
import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import equationnet as en
from equationnet.cli import main
from equationnet.parse import parse_equation

FAST = ["equation_fit", "poly", "spline"]


def logistic(n=150, t_end=8.0, noise=0.01, seed=0):
    t = np.linspace(0, t_end, n)
    u = 1 / (1 + 9 * np.exp(-t))
    return t, u + noise * np.random.default_rng(seed).standard_normal(n)


# ---- the verdict ----------------------------------------------------------------

def test_summary_says_no_sign_wrong_for_the_right_equation():
    t, u = logistic()
    r = en.fit("u_t = r*u*(1 - u/K)", {"t": t, "u": u}, models=FAST, verbose=False)
    s = r.summary()
    assert s.startswith("verdict:   no sign your equation is wrong")
    assert "Not proof it is complete" in s and "constants: " in s and "returned:  " in s
    assert set(r.constants) == {"K", "r"} and abs(r.constants["K"][0] - 1) < 0.02
    ck = r.checks()
    assert ck["held_out"]["ran"] and not ck["held_out"]["warned"]
    assert ck["leftover_shape"]["ran"] and not ck["leftover_shape"]["warned"]


def test_summary_says_incomplete_and_voids_the_constants_for_a_wrong_equation():
    t, u = logistic()
    r = en.fit("u_t = r*u", {"t": t, "u": u}, models=FAST, verbose=False)
    s = r.summary()
    assert "looks incomplete" in s and "2 checks" in s
    assert "mean little while the equation looks incomplete" in s
    assert "it does not use your equation" in s           # a data-only model is returned
    assert r.checks()["leftover_shape"]["warned"] and r.checks()["held_out"]["warned"]
    # the table's reason for the pick no longer claims an equation model was returned
    assert "constrains most is returned" not in r.table()


def test_summary_says_when_a_check_did_not_run_and_constants_are_loose():
    t, u = logistic(60, t_end=1.5, seed=1)
    r = en.fit("u_t = r*u*(1 - u/K)", {"t": t, "u": u}, models=FAST, verbose=False)
    assert "not pinned down: K" in r.summary()
    t, u = logistic(40)
    r = en.fit("u_t = r*u*(1 - u/K)", {"t": t, "u": u}, models=FAST, verbose=False)
    assert "leftover-shape check did not run (40 points" in r.summary()
    assert r.checks()["leftover_shape"] == {"ran": False, "warned": False,
                                            "why_not": "40 points; it needs at least 50"}


def test_residuals_are_in_order_of_the_variable():
    t, u = logistic()
    k = np.random.default_rng(2).permutation(len(t))
    r = en.fit("u_t = r*u*(1 - u/K)", {"t": t[k], "u": u[k]}, models=["equation_fit"], verbose=False)
    res = r.residuals()
    assert list(res) == ["t", "data", "fit", "leftover"]
    assert np.all(np.diff(res["t"]) > 0)
    assert np.allclose(res["data"] - res["fit"], res["leftover"])


# ---- your column names ----------------------------------------------------------

def test_columns_map_and_the_single_variable_is_read_as_t(tmp_path):
    t, u = logistic(80)
    path = tmp_path / "growth.csv"
    np.savetxt(path, np.column_stack([t, u]), delimiter=",", header="time_s,cells", comments="")
    r = en.fit("u' = r*u*(1 - u/K)", path, columns={"u": "cells"}, models=["equation_fit"],
               verbose=False)
    assert "your columns, as the equation names them: u = cells, t = time_s." in r.table()
    assert abs(r.constants["K"][0] - 1) < 0.05
    # the measured column found from the equation itself, primes on any variable name
    r2 = en.fit("cells' = r*cells*(1 - cells/K)", path, models=["equation_fit"], verbose=False)
    assert "read 'cells' as the measured column" in r2.table()
    assert r2.constants["K"][0] == pytest.approx(r.constants["K"][0], rel=1e-6)
    # predict by your names, by the equation's, or with a pandas Series of values
    pd = pytest.importorskip("pandas")
    df = pd.read_csv(path)
    a = r.best.predict(df)
    assert np.allclose(a, r.best.predict(df.time_s)) and np.allclose(a, r.best.predict({"t": t}))


def test_units_in_the_header_and_messages_that_point_the_way(tmp_path):
    t, u = logistic(80)
    path = tmp_path / "units.csv"
    np.savetxt(path, np.column_stack([t, u]), delimiter=",", header="t (s),u [mol/L]", comments="")
    r = en.fit("u_t = r*u*(1 - u/K)", path, models=["equation_fit"], verbose=False)
    assert "t = t (s)" in r.table() and "u = u [mol/L]" in r.table()
    two = tmp_path / "two.csv"
    np.savetxt(two, np.column_stack([t, u]), delimiter=",", header="time_s,temp_C", comments="")
    with pytest.raises(ValueError, match=r"columns=\{'u': 'temp_C'\}"):
        en.fit("u_t = -k*u", two, models=["equation_fit"], verbose=False)
    with pytest.raises(ValueError, match="pass a dict"):
        en.fit("u_t = -k*u", np.column_stack([t, u]), verbose=False)
    bare = tmp_path / "bare.csv"
    np.savetxt(bare, np.column_stack([t, u]), delimiter=",")
    with pytest.raises(ValueError, match="no header row"):
        en.fit("u_t = -k*u", bare, verbose=False)
    sheet = tmp_path / "data.xlsx"
    sheet.write_bytes(b"PK\x03\x04 not really a sheet")
    with pytest.raises(ValueError, match="Save As > CSV"):
        en.fit("u_t = -k*u", sheet, verbose=False)
    latin = tmp_path / "latin.csv"
    latin.write_bytes(("t,u\n" + "".join(f"{a},{b}\n" for a, b in zip(t, u))).encode("latin-1")
                      .replace(b"t,u", b"t,u", 1))
    latin.write_bytes(b"t,u\xb0\n".replace(b"u\xb0", b"u") + b"".join(f"{a},{b}\n".encode() for a, b in zip(t, u)))
    en.fit("u_t = r*u*(1 - u/K)", latin, models=["equation_fit"], verbose=False)


# ---- notation variants: read, and said ---------------------------------------------

@pytest.mark.parametrize("text,target,derivs,params,said", [
    ("du/dt = -k*u", "u", {"u_t"}, ["k"], "du/dt as u_t"),
    ("d2x/dt2 + w^2*x = 0", "x", {"x_tt"}, ["w"], "d2x/dt2 as x_tt"),
    ("u'(t) = -k*u", "u", {"u_t"}, ["k"], "u'(t) as u'"),
    ("u_t = A*e^(-a*t) - k*u", "u", {"u_t"}, ["A", "a", "k"], "Euler's number"),
    ("u_t = -Exp(-k*u)", "u", {"u_t"}, ["k"], "Exp(...) as exp(...)"),
    ("u_t = -ku", "u", {"u_t"}, ["ku"], "if you mean k times u, write k*u"),
    ("u_t = -k(u - a)", "u", {"u_t"}, ["a"], "to multiply, write k*("),
])
def test_notation_variants_are_read_and_said(text, target, derivs, params, said):
    eq = parse_equation(text, target=target)
    assert set(eq.derivs) == derivs and eq.params == params
    assert any(said in r for r in eq.readings)


def test_plain_notation_says_nothing():
    for text in ("u_t = -k*u", "u'' + c*u' + k*u = 0", "u_t = f(u)", "T' = -k*(T - Ta)",
                 "u_tt + mu*u_t + k*u = 0", "u_t = nu*u_xx", "u_t = -u/tau"):
        assert parse_equation(text, target="T" if "T" in text else "u").readings == []


# ---- numbers that were wrong ---------------------------------------------------------

def test_tiny_data_fits_like_unit_data():
    t = np.linspace(0, 6, 150)
    u = 2 * np.exp(-0.5 * t) * (1 + np.random.default_rng(3).normal(0, 0.01, 150))
    k1 = en.fit("u_t = -k*u", {"t": t, "u": u}, models=["equation_fit"], verbose=False).constants["k"]
    k9 = en.fit("u_t = -k*u", {"t": t, "u": u * 1e-9}, models=["equation_fit"], verbose=False).constants["k"]
    assert k9[0] == pytest.approx(k1[0], rel=1e-6) and k9[1] == pytest.approx(k1[1], rel=1e-3)


def test_standard_errors_do_not_depend_on_how_a_constant_is_scaled():
    from equationnet import templates
    ns = {"np": np}
    exec(templates.UFUNC_POLY, ns)
    rng = np.random.default_rng(0)
    J = rng.standard_normal((50, 3))
    r = 0.1 * rng.standard_normal(50)
    se = ns["standard_errors"](J, r)
    scale = np.array([1.0, 1e12, 1.0])            # the second constant written 1e12 times smaller
    se2 = ns["standard_errors"](J * scale, r)
    assert np.all(np.isfinite(se2)) and np.allclose(se2 * scale, se)


def test_data_only_predict_outside_the_data_warns():
    t, u = logistic(80)
    r = en.fit("u_t = r*u*(1 - u/K)", {"t": t, "u": u}, models=["poly"], verbose=False)
    with pytest.warns(UserWarning, match="outside the range"):
        r.best.predict([100.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r.best.predict([1.0, 2.0])


# ---- the command line ------------------------------------------------------------------

def test_cli_slips_get_one_line_fixes(capsys, tmp_path):
    assert main(["fit", "data.csv", "u_t = -k*u"]) == 2
    assert "the equation comes first" in capsys.readouterr().err
    assert main(["fit", "u_t", "=", "-k*u", "data.csv"]) == 2
    assert "put the equation in quotes" in capsys.readouterr().err


def test_cli_columns_summary_and_residuals(capsys, tmp_path):
    t, u = logistic(80)
    path = tmp_path / "coffee.csv"
    np.savetxt(path, np.column_stack([t, u]), delimiter=",", header="time_s,temp_C", comments="")
    out = tmp_path / "res.csv"
    assert main(["fit", "u' = r*u*(1 - u/K)", str(path), "--columns", "u=temp_C",
                 "--models", "equation_fit", "--residuals", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.index("verdict:") < text.index("rank model")
    assert "result." not in text and "pick=" not in text      # no Python in terminal output
    assert out.read_text().splitlines()[0] == "t,data,fit,leftover"
    assert main(["fit", "u_t = -k*u", str(path), "--models", "equation_fit"]) == 2
    assert "--columns u=temp_C" in capsys.readouterr().err


# ---- second round (recheck.md) -----------------------------------------------------------

def test_hints_name_the_equations_own_target_and_columns_take_names_without_units(tmp_path):
    t, u = logistic(80)
    path = tmp_path / "c.csv"
    path.write_text("time (s),temp (C)\n" + "".join(f"{a},{b}\n" for a, b in zip(t, u)), encoding="utf-8")
    with pytest.raises(ValueError, match=r"columns=\{'T': 'temp'\}"):
        en.fit("T' = r*T*(1 - T/K)", path, models=["equation_fit"], verbose=False)
    r = en.fit("T' = r*T*(1 - T/K)", path, columns={"T": "temp"}, models=["equation_fit"], verbose=False)
    assert "T = temp (C), t = time (s)." in r.table()


def test_verdict_does_not_overclaim_when_no_check_ran():
    t = np.linspace(0, 4, 8)
    r = en.fit("u_t = -k*u", {"t": t, "u": 2 * np.exp(-0.7 * t)}, models=["equation_fit", "poly"],
               verbose=False)
    assert r.summary().startswith("verdict:   not checked: neither equation check ran")


def test_predict_nan_in_nan_out_and_range_edge_is_named():
    t, u = logistic(80)
    r = en.fit("u_t = r*u*(1 - u/K)", {"t": t, "u": u}, models=["equation_fit"], verbose=False)
    out = r.best.predict([np.nan, 1.0])
    assert np.isnan(out[0]) and np.isfinite(out[1])
    r = en.fit("u_t = r*u*(1 - u/K)", {"t": t, "u": u}, models=["equation_fit"],
               rules={"r": ">0", "K": (0.5, 0.8)}, verbose=False)
    note = [n for n in r.constant_notes() if n.startswith("K:")][0]
    assert "end of the range you stated" in note and "not determined" not in note


def test_cli_help_after_arguments_and_residuals_need_the_classical_fit(capsys):
    with pytest.raises(SystemExit):
        main(["fit", "u_t = -k*u", "data.csv", "-h"])
    assert "usage:" in capsys.readouterr().out
    assert main(["fit", "u_t = -k*u", "data.csv", "--models", "poly", "--residuals", "r.csv"]) == 2
    assert "add equation_fit to --models" in capsys.readouterr().err


# ---- third round: the items left open after 1.3.0 ----------------------------------------

def _cooling_csv(tmp_path, head="id,time_s,temp_C,label", n=31):
    t = np.arange(n) * 120.0
    u = 21.5 + 68.5 * np.exp(-0.0011 * t) + 0.2 * np.random.default_rng(3).standard_normal(n)
    rows = [f"{i},{a:g},{b:.4f},cup{i % 2}" for i, (a, b) in enumerate(zip(t, u))]
    path = tmp_path / "c.csv"
    path.write_text(head + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_unused_and_text_columns_are_left_out_and_the_time_column_found(tmp_path):
    r = en.fit("u' = -k*(u - Ta)", _cooling_csv(tmp_path), columns={"u": "temp_C"},
               models=["equation_fit"], verbose=False)
    assert abs(r.constants["k"][0] - 0.0011) < 5e-5
    tab = r.table()
    assert "left out columns 'id', 'label': not in the equation" in tab
    assert "read 'time_s' as the equation's variable t" in tab
    assert "t = time_s" in tab


def test_a_left_out_column_the_data_needs_still_stops():
    # a grid in x and t, written as if u depended on t only: without x the same t repeats
    t, x = np.meshgrid(np.linspace(0, 2, 10), np.linspace(0, 1, 8))
    u = (1 + x) * np.exp(-0.9 * t)
    data = {"t": t.ravel(), "x": x.ravel(), "u": u.ravel()}
    with pytest.raises(ValueError, match=r"'x' are not in the equation.*appears more than once"):
        en.fit("u_t = -k*u", data, models=["equation_fit"], verbose=False)


def test_the_guessed_variable_note_uses_the_equation_s_letter():
    x = np.linspace(0, 3, 40)
    data = {"pos": x, "id": np.arange(40.0)[::-1], "u": 2 * np.exp(-0.7 * x)}
    r = en.fit("u_x = -k*u", data, models=["equation_fit"], verbose=False)
    tab = r.table()
    assert "read 'pos' as the equation's variable x" in tab and "columns={'x': ...}" in tab


def test_a_text_column_the_equation_uses_still_stops(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("t,u\n0,1\n1,abc\n2,3\n3,4\n4,5\n5,6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'abc' is not a number"):
        en.fit("u_t = -k*u", path, models=["equation_fit"], verbose=False)


def test_no_time_column_and_no_way_to_tell_says_which_to_name(tmp_path):
    t, u = logistic(40)
    data = {"a": t, "b": t * 2, "u": u}
    with pytest.raises(ValueError, match=r"columns=\{'t': 'a'\}"):
        en.fit("u' = r*u*(1 - u/K)", data, models=["equation_fit"], verbose=False)


def test_learned_function_is_shown_and_returned():
    t = np.linspace(0, 8, 120)
    u = 50 / (1 + 49 * np.exp(-0.8 * t)) + 0.2 * np.random.default_rng(0).standard_normal(120)
    r = en.fit("u_t = f(u)", {"t": t, "u": u}, models=["equation_fit", "poly"], verbose=False)
    line = next(x for x in r.summary().splitlines() if x.startswith("learned:"))
    assert line.startswith("learned:   f(u) = ") and "a cubic" in line
    d = r.learned()
    assert set(d) == {"u", "f", "model"} and len(d["u"]) == 50
    assert abs(np.interp(25, d["u"], d["f"]) - 10.0) < 1.0       # true f(25) = 0.8*25*(1 - 25/50)
    with pytest.raises(RuntimeError):
        en.fit("u_t = -k*u", {"t": t, "u": u}, models=["equation_fit"], verbose=False).learned()


def test_cli_options_first_predict_at_values_and_out_file(tmp_path, capsys):
    from equationnet.cli import _equation_and_data_first
    assert _equation_and_data_first(["fit", "--known", "k=1", "c=2", "u_t = -k*u", "d.csv",
                                     "--models", "poly", "spline"]) == \
        ["fit", "u_t = -k*u", "d.csv", "--known", "k=1", "c=2", "--models", "poly", "spline"]
    path = _cooling_csv(tmp_path, head="id,time_s,temp_C,label")
    code = main(["fit", "--columns", "u=temp_C", "u' = -k*(u - Ta)", str(path), "--models",
                 "equation_fit", "--predict-at", "4000,5000"])
    out = capsys.readouterr().out
    assert code == 0 and "4000  ->" in out and "5000  ->" in out
    assert main(["fit", "u' = -k*(u - Ta)", str(path), "--predict-at", "soon"]) == 2
    assert "not numbers" in capsys.readouterr().err
    assert main(["fit", "u' = -k*(u - Ta)", str(path), "--out", str(path)]) == 2
    assert "is a file" in capsys.readouterr().err
