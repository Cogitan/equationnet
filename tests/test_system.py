"""Systems of equations (research/systems/PLAN.md): parsing, inputs said in words, a quick
fit, the command line. The bars themselves are graded by research/systems/harness.py."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import equationnet as en
from equationnet.cli import main
from equationnet.parse import EquationError
from equationnet.system import parse_system

FAST = ["equation_fit", "poly", "spline"]
AB = ["A' = -k1*A", "B' = k1*A - k2*B"]


def chain(n=80, noise=0.01, seed=0, k1=0.5, k2=0.15):
    t = np.linspace(0, 30, n)
    s = solve_ivp(lambda tt, y: [-k1 * y[0], k1 * y[0] - k2 * y[1]], (0, 30), [10.0, 0.0],
                  t_eval=t, rtol=1e-10, atol=1e-12)
    rng = np.random.default_rng(seed)
    A = s.y[0] + noise * 10 * rng.standard_normal(n)
    B = s.y[1] + noise * 6 * rng.standard_normal(n)
    return {"t": t, "A": A, "B": B}


# ---- reading the system --------------------------------------------------------

def test_targets_are_the_quantities_whose_derivatives_the_equations_give():
    s = parse_system(["F' = c*R*F - d*F", "R' = a*R - b*R*F"], ["R", "F"])
    assert s.targets == ["F", "R"] and s.params == ["c", "d", "a", "b"]
    assert s.states == [("F", "F", 0), ("R", "R", 0)]


def test_second_order_equations_carry_their_velocity_as_a_state():
    s = parse_system(["x1'' + c*x1' + k*x1 + g*(x1 - x2) = 0",
                      "x2'' + c*x2' + k*x2 + g*(x2 - x1) = 0"], ["x1", "x2"])
    assert s.order == {"x1": 2, "x2": 2}
    assert [st[0] for st in s.states] == ["x1", "x1_t", "x2", "x2_t"]


def test_shared_and_known_constants():
    s = parse_system(["S' = -beta*S*I/N", "I' = beta*S*I/N - gamma*I", "Rc' = gamma*I"],
                     ["S", "I", "Rc"], known={"N": 1000})
    assert s.params == ["beta", "gamma"] and s.known == {"N": 1000.0}


@pytest.mark.parametrize("eqs, measured, words", [
    (["A' = -k*A"], ["A"], "two to four"),
    (["A' = -k*A", "A' = -j*A"], ["A"], "two equations give the derivative of A"),
    (["A' = -k*A", "B' = k*A - E'"], ["A", "B"], "no data column"),
    (["A' = -k*A", "B' + A' = 0"], ["A", "B"], "derivatives of A, B"),
    (["A' = -k*A", "B = 2*A"], ["A", "B"], "no derivative"),
    (["A' = -k*A", "B' = f(A)"], ["A", "B"], "unknown functions"),
])
def test_systems_it_cannot_take_stop_with_a_reason(eqs, measured, words):
    with pytest.raises(EquationError, match=words):
        parse_system(eqs, measured)


def test_a_known_value_in_no_equation_stops():
    with pytest.raises(EquationError, match="in none of the equations"):
        parse_system(AB, ["A", "B"], known={"q": 1})


# ---- the fit ---------------------------------------------------------------------

def test_a_right_system_fits_and_says_so():
    r = en.fit(AB, chain(), models=FAST, verbose=False)
    assert r.summary().startswith("verdict:   no sign your system is wrong")
    assert r.best.name == "equation_fit"
    k1, se1 = r.constants["k1"]
    k2, se2 = r.constants["k2"]
    assert abs(k1 - 0.5) < 4 * se1 + 0.01 and abs(k2 - 0.15) < 4 * se2 + 0.01
    assert set(r["equation_fit"].target_rmse) == {"A", "B"}
    p = r.predict([1.0, 2.0])
    assert set(p) == {"t", "A", "B"} and p["A"].shape == (2,)
    assert "noise units" in r.table() and "the system checks found nothing to place" in r.table()


def test_pinn_and_physics_polynomial_say_they_do_not_apply():
    r = en.fit(AB, chain(), models=["equation_fit", "pinn", "poly_physics"], verbose=False)
    assert r["pinn"].status.startswith("not applicable") and r["poly_physics"].status.startswith("not applicable")


def test_your_own_models_stop_for_systems():
    with pytest.raises(ValueError, match="your own"):
        en.fit(AB, chain(), models=[lambda X: X[:, 0]], verbose=False)


def test_noise_must_name_every_quantity():
    with pytest.raises(ValueError, match="noise level for each quantity"):
        en.fit(AB, chain(), noise={"A": 0.1}, models=FAST, verbose=False)
    r = en.fit(AB, chain(), noise={"A": 0.1, "B": 0.06}, models=FAST, verbose=False)
    assert r.sigma == {"A": 0.1, "B": 0.06} and "as you gave them" in r.table()


def test_noise_is_for_systems_only():
    with pytest.raises(ValueError, match="systems"):
        en.fit("u' = -k*u", {"t": [0, 1, 2], "u": [1, 0.5, 0.25]}, noise={"u": 1})


def test_few_rows_fall_back_to_the_spread_and_say_so():
    r = en.fit(AB, chain(n=30), models=FAST, verbose=False)
    assert "rough" in r.table() and "spread" in r.table()


def test_times_rounded_in_a_csv_still_count_as_evenly_spaced(tmp_path):
    d = chain(n=60)
    f = tmp_path / "chain.csv"
    f.write_text("t,A,B\n" + "".join(f"{a:.6g},{b:.6g},{c:.6g}\n" for a, b, c in zip(d["t"], d["A"], d["B"])))
    r = en.fit(AB, f, models=["equation_fit"], verbose=False)
    assert "differences between neighboring points" in r.sigma_how and "rough" not in r.table()


def test_repeated_times_stop():
    d = chain(n=20)
    d["t"][3] = d["t"][2]
    with pytest.raises(ValueError, match="times repeat"):
        en.fit(AB, d, models=FAST, verbose=False)


def test_an_unused_column_is_named():
    d = chain()
    d["C"] = np.ones_like(d["t"])
    r = en.fit(AB, d, models=FAST, verbose=False)
    assert "'C'" in r.table() and "in none of the equations" in r.table()


def test_scripts_are_saved_and_run_standalone(tmp_path):
    r = en.fit(AB, chain(), models=FAST, verbose=False)
    paths = r.save_scripts(tmp_path)
    names = sorted(p.name for p in paths)
    assert "equation_fit.py" in names and "poly_A.py" in names and "spline_B.py" in names
    ns = {"__name__": "x"}
    exec((tmp_path / "equation_fit.py").read_text(encoding="utf-8"), ns)
    d = chain()
    st = ns["train"](d["t"].reshape(-1, 1), np.column_stack([d["A"], d["B"]]))
    assert abs(st["P"]["k1"] - 0.5) < 0.05


CUBIC = ["x' = -k*x**3", "y' = k*x**3 - c*y"]


def cubic(n=60, x0=2.0, k=0.5, c=0.3):
    """x blows up backwards: from x0 at t=0 it reaches infinity at t = -1/(2*k*x0**2) = -0.25."""
    t = np.linspace(0, 10, n)
    s = solve_ivp(lambda tt, v: [-k * v[0] ** 3, k * v[0] ** 3 - c * v[1]], (0, 10), [x0, 0.0],
                  t_eval=t, rtol=1e-10, atol=1e-12)
    rng = np.random.default_rng(1)
    return {"t": t, "x": s.y[0] + 0.01 * rng.standard_normal(n), "y": s.y[1] + 0.01 * rng.standard_normal(n)}


def test_a_failed_backward_solve_leaves_the_forward_predictions_alone():
    # before the fix, one failed backward solve blanked every prediction (stage 4, S5 seed 9202)
    r = en.fit(CUBIC, cubic(), models=["equation_fit"], predict_at=[-1.0, 1.0, 5.0], verbose=False)
    p = r.predict([-1.0, 1.0, 5.0])
    assert np.isnan(p["x"][0]) and np.isnan(p["y"][0])
    assert np.all(np.isfinite(p["x"][1:])) and np.all(np.isfinite(p["y"][1:]))
    assert "no prediction (NaN) at 1 of your predict_at times, all before the first data time" in r.table()


def test_a_solve_that_fails_before_its_first_time_gives_nan_not_an_error():
    # solve_ivp leaves y as an empty list when it fails before reaching any requested time;
    # 1.4.0 indexed it as an array (TypeError on the CI's Python 3.10 jobs, the test above)
    from types import SimpleNamespace
    from equationnet import system as sm
    ns = sm._run(sm.render_system(parse_system(CUBIC, ["x", "y"])), "equation_fit_system")
    real = ns["solve_ivp"]

    def solve_ivp(f, span, y0, **kw):
        if span[1] < span[0]:                # every backward solve fails at once
            return SimpleNamespace(success=False, status=-1, t=[], y=[])
        return real(f, span, y0, **kw)

    ns["solve_ivp"] = solve_ivp
    P, y0, ts = {"k": 0.5, "c": 0.3}, [2.0, 0.0], np.array([-1.0, 1.0, 5.0])
    out = ns["simulate"](P, y0, 0.0, ts, partial=True)
    assert np.all(np.isnan(out[:, 0])) and np.all(np.isfinite(out[:, 1:]))
    assert ns["simulate"](P, y0, 0.0, ts) is None


def test_held_out_points_the_equations_cannot_reach_are_left_out_of_every_score(monkeypatch):
    from equationnet import system as sm
    from equationnet.fit import _split
    d = chain()
    X = d["t"].reshape(-1, 1)
    seed = next(s for s in range(100) if not _split(X, d["t"], ["t"], "random", 0.2, s, time="t")[0][0])
    real = sm._run

    def run(script, name):                   # the equation fit cannot reach times before its data
        ns = real(script, name)
        if name == "equation_fit_system":
            pr = ns["predict"]

            def predict(st, T):
                P = np.array(pr(st, T), float)
                P[np.asarray(T, float)[:, 0] < st["t0"]] = np.nan
                return P
            ns["predict"] = predict
        return ns
    monkeypatch.setattr(sm, "_run", run)
    r = en.fit(AB, d, models=FAST, seed=seed, verbose=False)
    assert all(c.ok for c in r.candidates.values())
    n_te = r.n_holdout
    assert all(len(c.holdout_errors) == 2 * (n_te - 1) for c in r.candidates.values())
    assert "1 held-out point before the first training time (t=0) was left out of every model's score" in r.table()


# ---- command line ----------------------------------------------------------------

def test_cli_takes_several_equations(tmp_path, capsys):
    d = chain()
    f = tmp_path / "ab.csv"
    np.savetxt(f, np.column_stack([d["t"], d["A"], d["B"]]), delimiter=",", header="t,A,B", comments="")
    assert main(["fit", *AB, str(f), "--models", *FAST, "--predict-at", "31,32"]) == 0
    out = capsys.readouterr().out
    assert "no sign your system is wrong" in out and "t = 31" in out


def test_cli_target_is_refused_for_systems(tmp_path, capsys):
    d = chain()
    f = tmp_path / "ab.csv"
    np.savetxt(f, np.column_stack([d["t"], d["A"], d["B"]]), delimiter=",", header="t,A,B", comments="")
    assert main(["fit", *AB, str(f), "--target", "A"]) == 2
    assert "--target is for one equation" in capsys.readouterr().err


def test_checks_say_why_they_did_not_run_without_the_classical_fit():
    r = en.fit(["R' = a*R - b*R*F", "F' = c*R*F - d*F"], en.example_data("predator_prey"),
               models=["spline", "poly"], verbose=False)
    tab = r.table()
    assert "not run: not run" not in tab
    assert tab.count("not run: the classical fit did not run") == 3
