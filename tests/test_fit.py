import subprocess
import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import equationnet as en
from equationnet.cli import main

FAST = {"pinn": {"steps": 150, "lbfgs": 20, "collocation": 128},
        "poly_physics": {"steps": 150, "lbfgs": 20, "collocation": 128},
        "nn": {"steps": 150, "lbfgs": 20}}


def oscillator(n=40, noise=0.0, seed=0):
    t = np.linspace(0, 6, n)
    sol = solve_ivp(lambda tt, s: [s[1], -0.3 * s[1] - 4.0 * s[0]], (0, 6), [1.0, 0.0],
                    t_eval=t, rtol=1e-10, atol=1e-12)
    return t, sol.y[0] + noise * np.random.default_rng(seed).standard_normal(n)


def heat(nx=11, nt=11, D=0.1):
    x, t = np.linspace(0, 1, nx), np.linspace(0, 0.5, nt)
    XX, TT = np.meshgrid(x, t)
    U = np.exp(-D * np.pi ** 2 * TT) * np.sin(np.pi * XX)
    return {"x": XX.ravel(), "t": TT.ravel(), "u": U.ravel()}


def test_every_model_runs_on_an_ode():
    t, u = oscillator()
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, config=FAST, verbose=False)
    for c in r.candidates.values():
        assert c.ok, (c.name, c.status)
        assert np.isfinite(c.holdout_rmse)
    assert set(r["pinn"].params) == {"c", "k"}
    assert r["nn"].params == {}
    assert "best:" in r.table()


def test_classical_fit_recovers_constants_on_clean_data():
    t, u = oscillator()
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["equation_fit"], verbose=False)
    p = r["equation_fit"].params
    assert abs(p["c"] - 0.3) < 1e-3 and abs(p["k"] - 4.0) < 1e-3


def test_classical_ode_finds_the_frequency_and_flags_the_alias():
    """20 evenly spaced noisy points over ~3 swings: the regression start is useless here and
    a spring at k~99 passes through the same sample points. The fit must find k=4, pick it
    over the alias, and say an alias exists."""
    t = np.linspace(0, 10, 20)
    sol = solve_ivp(lambda tt, s: [s[1], -0.3 * s[1] - 4.0 * s[0]], (0, 10), [1.0, 0.0],
                    t_eval=t, rtol=1e-10, atol=1e-12)
    u = sol.y[0] + 0.05 * np.random.default_rng(0).standard_normal(len(t))
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["equation_fit"],
               holdout=0.05, verbose=False)
    c = r["equation_fit"]
    assert abs(c.params["k"] - 4.0) < 0.2 and abs(c.params["c"] - 0.3) < 0.1
    assert c.note and "equally well" in c.note and "note (" in r.table()


@pytest.mark.parametrize("model", ["equation_fit", "poly_physics", "pinn"])
def test_constants_far_from_one_are_found(model):
    """Real yeast data has a carrying capacity near 665. The physics models used to start
    every constant at 1 and stall there (K = 1.6)."""
    t = np.arange(19.0)
    u = 665 / (1 + (665 / 9.6 - 1) * np.exp(-0.53 * t))
    r = en.fit("u_t = r*u*(1 - u/K)", {"t": t, "u": u}, models=[model], config=FAST, verbose=False)
    p = r[model].params
    assert abs(p["K"] / 665 - 1) < 0.05 and abs(p["r"] / 0.53 - 1) < 0.1, p


def test_standard_errors_cover_the_truth_and_print():
    t = np.arange(19.0)
    clean = 665 / (1 + (665 / 9.6 - 1) * np.exp(-0.53 * t))
    u = clean + 5.0 * np.random.default_rng(125).standard_normal(19)   # starts near zero: a noisy
    r = en.fit("u_t = r*u*(1 - u/K)", {"t": t, "u": u},                 # smooth curve dips below
               models=["equation_fit"], holdout=0.05, verbose=False)     # it, which used to break the fit
    c = r["equation_fit"]
    for name, true in (("K", 665), ("r", 0.53)):
        assert 0 < c.param_se[name] < 0.05 * true
        assert abs(c.params[name] - true) < 3 * c.param_se[name]
    assert "K=" in r.table() and "+-" in r.table() and "not pinned down" not in r.table()


def test_a_constant_the_data_cannot_determine_is_flagged():
    """u_t = -(a + b)*u: only a + b is determined, so a and b each get an error far larger
    than their values (infinite in exact arithmetic; the fit's numerical gradients leave
    a trace of difference between the two)."""
    t = np.linspace(0, 3, 30)
    u = 2 * np.exp(-0.8 * t) + 0.01 * np.random.default_rng(0).standard_normal(30)
    r = en.fit("u_t = -(a + b)*u", {"t": t, "u": u}, models=["equation_fit"], verbose=False)
    c = r["equation_fit"]
    assert abs(c.params["a"] + c.params["b"] - 0.8) < 0.02
    for name in ("a", "b"):
        assert c.param_se[name] > 2 * abs(c.params[name])
    table = r.table()
    assert "not pinned down: a:" in table and "known={'a': ...}" in table


def test_classical_pde_reports_a_standard_error():
    r = en.fit("u_t = D*u_xx", heat(), models=["equation_fit"], verbose=False)
    se = r["equation_fit"].param_se["D"]
    assert 0 < se < 0.01


def test_classical_pde_recovers_diffusivity():
    r = en.fit("u_t = D*u_xx", heat(), models=["equation_fit"], verbose=False)
    assert abs(r["equation_fit"].params["D"] - 0.1) < 0.01


def test_not_applicable_is_stated_in_words():
    d = heat()
    r = en.fit("u_tt = c^2*u_xx", d, models=["equation_fit"], verbose=False)
    st = r["equation_fit"].status
    assert st.startswith("not applicable") and "u_tt" in st


def test_forecast_split_holds_out_the_end():
    t, u = oscillator()
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["spline"],
               split="forecast", cv=1, verbose=False)
    assert r.folds == 1 and r.n_holdout == 8 and r.n_train == 32


def test_small_data_is_cross_validated_and_retrained_on_everything():
    t, u = oscillator(40, noise=0.02)
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["spline", "poly"], cv="auto",
               verbose=False)
    assert r.folds == 5 and r.n_train == 40 and r.n_holdout == 8
    c = r["spline"]
    assert len(c.fold_rmse) == 5 and c.holdout_rmse == pytest.approx(np.mean(c.fold_rmse))
    assert "5-fold cross-validation" in r.table() and "retrained on all 40" in r.table()
    # large data keeps one split
    t2, u2 = oscillator(60)
    r2 = en.fit("u_tt + c*u_t + k*u = 0", {"t": t2, "u": u2}, models=["spline"], cv="auto",
                verbose=False)
    assert r2.folds == 1 and r2.n_train == 48
    # the default is one split
    r3 = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["spline"], verbose=False)
    assert r3.folds == 1 and r3.n_train == 32


def wavy(n=100, noise=0.05, seed=3):
    t = np.linspace(0, 15, n)
    return t, np.sin(2.5 * t) * np.exp(0.05 * t) + noise * np.random.default_rng(seed).standard_normal(n)


def test_the_smoothing_spline_follows_wavy_data():
    # SciPy's own smoothness choice cannot reach the small values this needs on a 0-1
    # time scale, so the 1.0-1.3.1 spline came out nearly flat here (research/spline-fix)
    t, u = wavy()
    r = en.fit("u_t = k*u", {"t": t, "u": u}, models=["spline"], verbose=False)
    assert r["spline"].holdout_rmse < 2 * 0.05


def test_the_smoothing_spline_does_not_depend_on_the_time_unit():
    t, u = wavy()
    a = en.fit("u_t = k*u", {"t": t, "u": u}, models=["spline"], verbose=False)
    pa = np.asarray(a["spline"].predict(t), float)
    for s in (1e-6, 1e6):
        b = en.fit("u_t = k*u", {"t": t * s, "u": u}, models=["spline"], verbose=False)
        assert b["spline"].holdout_rmse == pytest.approx(a["spline"].holdout_rmse, rel=1e-6)
        pb = np.asarray(b["spline"].predict(t * s), float)
        assert np.max(np.abs(pb - pa)) <= 1e-6 * np.max(np.abs(pa))


def test_forecast_folds_always_train_on_the_past():
    from equationnet.fit import _folds
    t = np.linspace(0, 1, 40)
    folds = _folds(t[:, None], t, ["t"], "forecast", 0.2, 0, 3)
    assert len(folds) == 3
    for train, test in folds:
        assert test.sum() == 8 and train.sum() >= 16      # windows do not overlap (stage F)
        assert t[train].max() < t[test].min()
    assert folds[0][1][-1] and not folds[1][1][-1]      # first origin = the ordinary split


def test_random_folds_score_every_point_once():
    from equationnet.fit import _folds
    t = np.linspace(0, 1, 23)
    folds = _folds(t[:, None], t, ["t"], "random", 0.2, 3, 5)
    assert np.array_equal(sum(te.astype(int) for _, te in folds), np.ones(23, int))


def test_predict_at_extends_where_the_equation_is_enforced(monkeypatch):
    F = sys.modules["equationnet.fit"]
    seen = []
    real = F._train_eval
    monkeypatch.setattr(F, "_train_eval", lambda *a: seen.append(a[-1]) or real(*a))
    t, u = oscillator(40)
    en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["pinn"], cv=1,
           predict_at={"t": [9.0]}, config=FAST, verbose=False)
    assert seen and seen[0][1][0] == 9.0 and seen[0][0][0] == 0.0


def test_classical_pde_fills_in_a_missing_start_profile():
    """With the first time slice and most of the left edge removed, the start profile and
    edges are fitted instead of read off the data."""
    d = heat()
    keep = ~((d["t"] == 0) & (d["x"] > 0.15) & (d["x"] < 0.85))   # leaves 3 points at t=0
    keep &= ~((d["x"] == 0) & (d["t"] > 0.1))
    d = {k: v[keep] for k, v in d.items()}
    r = en.fit("u_t = D*u_xx", d, models=["equation_fit"], cv=1, holdout=0.05, verbose=False)
    c = r["equation_fit"]
    assert c.ok, c.status
    assert abs(c.params["D"] - 0.1) < 0.01
    x = np.linspace(0, 1, 21)
    start = c.predict(np.column_stack([x, np.zeros_like(x)]))
    assert np.max(np.abs(start - np.sin(np.pi * x))) < 0.05


def test_known_constant_is_not_fitted():
    t, u = oscillator()
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, known={"k": 4.0},
               models=["equation_fit"], verbose=False)
    assert set(r["equation_fit"].params) == {"c"}


def test_generate_without_data_mentions_equation():
    s = en.generate("u_t = D*u_xx", "pinn")
    assert "u_t = D*u_xx" in s and "def residual" in s and "def train" in s


def test_settings_are_never_ignored_silently():
    eq = "u_tt + c*u_t + k*u = 0"
    a = en.generate(eq, "pinn", config={"steps": 123})
    assert a == en.generate(eq, "pinn", config={"pinn": {"steps": 123}}) and "STEPS = 123" in a
    with pytest.raises(ValueError, match="does not use"):
        en.generate(eq, "spline", config={"steps": 123})
    with pytest.raises(ValueError, match="unknown model"):
        en.fit(eq, {"t": [0, 1, 2, 3], "u": [1, 0, -1, 0]}, config={"pnn": {"steps": 1}}, verbose=False)


def test_tie_rule_returns_the_simplest_model_within_noise():
    from equationnet.fit import Candidate, Result
    rng = np.random.default_rng(0)
    noise = 0.05 * rng.standard_normal(30)

    def cand(name, errors):
        c = Candidate(name, name, name in ("equation_fit", "pinn"))
        c.fold_errors = [errors]
        c.holdout_rmse = float(np.sqrt(np.mean(errors ** 2)))
        return c

    # the classical fit makes the same size of errors, on different points, 1% larger
    tie = {"pinn": cand("pinn", noise), "equation_fit": cand("equation_fit", 1.01 * noise[::-1]),
           "nn": cand("nn", noise + 0.2)}
    r = Result(None, "random", 100, 30, tie)
    assert r.ranked[0].name == "pinn"
    assert {c.name for c in r.tied} == {"pinn", "equation_fit"} and r.best.name == "equation_fit"
    assert Result(None, "random", 100, 30, tie, pick="lowest").best.name == "pinn"
    clear = {"pinn": cand("pinn", noise), "equation_fit": cand("equation_fit", noise + 0.1)}
    r2 = Result(None, "random", 100, 30, clear)
    assert [c.name for c in r2.tied] == ["pinn"] and r2.best.name == "pinn"


def test_underfitting_data_only_models_do_not_tie_with_a_much_better_built_in():
    """1.1 (TESTPLAN.md, "1.1"): when every data-only model underfits, their training
    error is their misfit, not the noise; models 40 times worse than the lowest built-in
    model were marked tied in 1.0.0, with a false "models disagree" line."""
    t = np.linspace(0, 5, 120)
    u = 1 + 2 * t + 0.5 * np.sin(25 * t) + np.random.default_rng(1).normal(0, 0.01, 120)
    # without the spline: since its smoothness is chosen by cross-validation (research/
    # spline-fix) it follows this wiggle by nearly interpolating, and its training error of
    # about 0 would keep the noise floor, and so the cap tested here, out of play
    r = en.fit("u_t = 2 + 12.5*b*cos(25*t)", {"t": t, "u": u}, seed=1, verbose=False,
               models=["equation_fit", "pinn", "poly_physics", "poly", "nn"])
    assert r.ranked[0].name == "equation_fit"
    assert min(c.train_rmse for c in r.candidates.values() if c.ok and not c.uses_equation) > 0.3
    assert [c.name for c in r.tied] == ["equation_fit"]
    assert r.best.name == "equation_fit"
    assert "within the noise" not in r.table() and not r.disagreement_notes()


def test_built_in_ties_use_the_generous_cap_whatever_is_lowest():
    """A built-in model ties with a built-in lowest through the noise floor capped at the
    upper bound from the lowest model's held-out residuals (_noise_bound), never above."""
    from scipy.stats import chi2
    from equationnet.fit import Candidate, Result, _noise_bound
    noise = 0.01 * np.random.default_rng(3).standard_normal(24)

    def cand(name, errors, uses, train=float("nan")):
        c = Candidate(name, name, uses, train_rmse=train)
        c.fold_errors = [errors]
        c.holdout_rmse = float(np.sqrt(np.mean(errors ** 2)))
        return c
    b = _noise_bound(noise)
    limit = np.sqrt(chi2.ppf(0.975, 24) / 24) * b        # largest RMS tied through the floor
    inside, outside = 0.97 * limit / np.sqrt(np.mean(noise ** 2)), 1.03 * limit / np.sqrt(np.mean(noise ** 2))
    cs = {"equation_fit": cand("equation_fit", noise, True),
          "poly": cand("poly", inside * noise[::-1], False, train=1.0),     # underfits: train RMS 1.0
          "spline": cand("spline", outside * noise[::-1], False, train=1.0)}
    r = Result(None, "random", 96, 24, cs)
    assert [c.name for c in r.tied] == ["equation_fit", "poly"]
    # with a data-only training error below the cap, it is the noise level, as in 0.0.1
    cs["poly"].train_rmse = cs["spline"].train_rmse = 0.5 * b
    assert [c.name for c in Result(None, "random", 96, 24, cs).tied] == ["equation_fit"]


def test_tie_is_explained_in_the_table():
    t = np.linspace(0, 10, 40)
    sol = solve_ivp(lambda tt, s: [s[1], -0.3 * s[1] - 4.0 * s[0]], (0, 10), [1.0, 0.0],
                    t_eval=t, rtol=1e-10, atol=1e-12)
    u = sol.y[0] + 0.05 * np.random.default_rng(1).standard_normal(40)
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["equation_fit", "poly", "spline"],
               verbose=False)
    if len(r.tied) > 1:
        assert "within the noise" in r.table() and r.best.name == "equation_fit"
    with pytest.raises(ValueError, match="pick"):
        en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["poly"], pick="best", verbose=False)


def test_models_run_fastest_first(capsys):
    t, u = oscillator()
    en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["equation_fit", "poly", "spline"])
    out = capsys.readouterr().out
    assert out.index("Polynomial") < out.index("Smoothing spline") < out.index("Equation fit")


@pytest.mark.parametrize("model", ["equation_fit", "pinn", "spline", "poly"])
def test_exported_script_runs_standalone(tmp_path, model):
    t, u = oscillator(30)
    csv = tmp_path / "data.csv"
    np.savetxt(csv, np.column_stack([t, u]), delimiter=",", header="t,u", comments="")
    script = en.generate("u_tt + c*u_t + k*u = 0", model,
                         config={"pinn": {"steps": 100, "lbfgs": 10, "collocation": 64}}
                         if model == "pinn" else None)
    path = tmp_path / f"{model}.py"
    path.write_text(script, encoding="utf-8")
    boot = ("import platform; platform._wmi_query = lambda *a, **k: (_ for _ in ()).throw(OSError()); "
            "import runpy, sys; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")
    out = subprocess.run([sys.executable, "-c", boot, str(path), str(csv)],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "rms error on the data" in out.stdout
    assert (tmp_path / f"data_{model}_pred.csv").exists()


def test_cli_script_and_models(capsys):
    assert main(["script", "u_t = -k*u", "--model", "equation_fit"]) == 0
    assert "def highest" in capsys.readouterr().out
    assert main(["models"]) == 0
    assert main(["script", "u_t = 1 = 2"]) == 2


def test_fit_leaves_the_callers_torch_settings_alone():
    """Torch models train on one thread in float64, then restore the caller's settings."""
    import torch
    torch.set_num_threads(3)
    before = torch.get_default_dtype(), torch.get_num_threads()
    t, u = oscillator()
    en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["pinn", "nn", "poly_physics"],
           config=FAST, verbose=False)
    assert (torch.get_default_dtype(), torch.get_num_threads()) == before


def test_example_data_ships_and_fits():
    p = en.example_data("spring")
    assert p.exists() and p.name == "spring.csv"
    with pytest.raises(ValueError, match="no example"):
        en.example_data("nope")


def test_predict_accepts_flat_input_with_one_variable():
    t, u = oscillator()
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["poly"], verbose=False)
    a = r.best.predict([[1.0], [2.0]])
    assert np.allclose(r.best.predict([1.0, 2.0]), a)
    assert r.best.predict(1.0).shape == (1,)
    with pytest.raises(ValueError, match="1 column"):
        r.best.predict([[1.0, 2.0]])


def test_predict_two_variables_needs_rows():
    r = en.fit("u_t = D*u_xx", heat(), models=["poly"], verbose=False)
    assert r.best.predict([0.5, 0.1]).shape == (1,)
    with pytest.raises(ValueError, match="one row per point with 2 columns"):
        r.best.predict([0.1, 0.2, 0.3])


def test_repr_is_the_summary_then_the_table():
    t, u = oscillator()
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["poly"], verbose=False)
    assert repr(r) == r.summary() + "\n\n" + r.table()
    assert r.summary().startswith("verdict:   your equation itself was not checked")
    assert r._repr_html_().startswith("<pre>")


def test_undifferentiated_column_is_named_in_a_note():
    t = np.linspace(0, 10, 40)
    v = 1 + 0.5 * np.sin(t)
    u = np.exp(-0.1 * t) + 0.01 * v
    r = en.fit("u_t = a*u - b*u*v", {"t": t, "v": v, "u": u}, models=["poly"], verbose=False)
    assert any("no derivative in v" in n for n in r.notes)
    assert "does not support that yet" in r.table()
    pde = en.fit("u_t = D*u_xx", heat(), models=["poly"], verbose=False)
    assert not any("no derivative in" in n for n in pde.notes)


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"equationnet {en.__version__}"


def test_predict_matches_named_columns_by_name():
    pd = pytest.importorskip("pandas")
    r = en.fit("u_t = D*u_xx", heat(), models=["poly"], verbose=False)   # variables x, t
    want = r.best.predict([[0.5, 0.1]])
    assert np.allclose(r.best.predict(pd.DataFrame({"t": [0.1], "x": [0.5]})), want)
    assert np.allclose(r.best.predict({"t": [0.1], "x": [0.5]}), want)
    assert np.allclose(r.best.predict(pd.Series({"t": 0.1, "x": 0.5})), want)
    with pytest.raises(ValueError, match="no column x"):
        r.best.predict({"t": [0.1]})
    with pytest.raises(ValueError, match="2-D"):
        r.best.predict(np.zeros((1, 2, 1)))


def _note_cands(eq_scale, n=30, lowest="nn"):
    """Classical fit with errors eq_scale times a data-only model's, on n held-out points."""
    from equationnet.fit import Candidate
    noise = 0.05 * np.random.default_rng(4).standard_normal(n)

    def cand(name, errors, uses):
        c = Candidate(name, name, uses, train_rmse=0.05)
        c.fold_errors = [errors]
        c.holdout_rmse = float(np.sqrt(np.mean(errors ** 2)))
        return c
    return {lowest: cand(lowest, noise, False),
            "equation_fit": cand("equation_fit", eq_scale * noise[::-1], True)}


def test_incomplete_equation_warning_needs_a_clear_margin():
    from equationnet.fit import Result
    from equationnet.parse import parse_equation
    eq = parse_equation("u_t = -k*u", target="u", indep=["t"])
    r = Result(eq, "random", 120, 30, _note_cands(3.0))
    assert len(r.equation_notes()) == 1 and "leaves something out" in r.equation_notes()[0]
    assert "equation may be incomplete:" in r.table()
    # beyond the tie rule but under 1.5x: silent (an exactly right equation does this)
    r = Result(eq, "random", 120, 30, _note_cands(1.3))
    assert "equation_fit" not in {c.name for c in r.tied} and r.equation_notes() == []
    # tied, lowest, too few points, or no classical fit: silent
    assert Result(eq, "random", 120, 30, _note_cands(1.0)).equation_notes() == []
    assert Result(eq, "random", 120, 30, _note_cands(0.5)).equation_notes() == []
    assert Result(eq, "random", 8, 2, _note_cands(5.0, n=2)).equation_notes() == []
    cs = _note_cands(3.0)
    cs["equation_fit"].status = "failed: test"
    assert Result(eq, "random", 120, 30, cs).equation_notes() == []
    # with an unknown function the cubic shape is named as a possible cause
    eqf = parse_equation("u_t = f(u)", target="u", indep=["t"])
    note = Result(eqf, "random", 120, 30, _note_cands(3.0)).equation_notes()[0]
    assert "f to be a cubic" in note


def _mm(n=150, noise=0.01, seed=0):
    t = np.linspace(0, 5, n)
    sol = solve_ivp(lambda tt, s: [-2.0 * s[0] / (0.5 + s[0])], (0, 5), [5.0], t_eval=t,
                    rtol=1e-10, atol=1e-12)
    u = sol.y[0]
    return t, u + noise * (u.max() - u.min()) * np.random.default_rng(seed).standard_normal(n)


def test_incomplete_equation_is_flagged_and_the_complete_one_is_not():
    """Michaelis-Menten elimination typed as first-order decay (bench/incomplete, case T6)."""
    t, u = _mm()
    models = ["equation_fit", "poly", "spline"]
    wrong = en.fit("u_t = -k*u", {"t": t, "u": u}, models=models, verbose=False)
    assert wrong.equation_notes() and "equation may be incomplete" in wrong.table()
    right = en.fit("u_t = -V*u/(K + u)", {"t": t, "u": u}, models=models, verbose=False)
    assert right.equation_notes() == []


# ---- leftover shape: the residual ratio, no noise level needed ----------------

def test_residual_ratio_is_near_one_for_noise_and_large_for_a_smooth_misfit():
    from equationnet.fit import residual_ratio
    rng = np.random.default_rng(7)
    white = rng.standard_normal(150)
    r, p = residual_ratio(white)
    assert 0.8 < r < 1.25 and p > 0.05
    smooth = np.sin(np.linspace(0, 6, 150)) + 0.1 * white
    r, p = residual_ratio(smooth)
    assert r > 10 and p == pytest.approx(1e-4)
    # no noise level: scaling the residuals changes nothing; fixed generator: same p every time
    assert residual_ratio(1000 * smooth) == pytest.approx((r, p))
    assert residual_ratio(white) == residual_ratio(white)
    assert residual_ratio(white, permutations=999)[1] >= 1 / 1000


def test_leftover_shape_flags_a_missing_term_and_not_the_complete_equation():
    t, u = _mm()
    wrong = en.fit("u_t = -k*u", {"t": t, "u": u}, models=["equation_fit"], verbose=False)
    assert wrong.shape["status"] == "ok" and wrong.shape["p"] < 0.01
    note = wrong.shape_notes()[0]
    assert note in wrong.equation_notes() and "needs no noise level" in note
    assert "correlated from one point to the next" in note       # what it cannot tell apart
    right = en.fit("u_t = -V*u/(K + u)", {"t": t, "u": u}, models=["equation_fit"], verbose=False)
    assert right.shape["p"] >= 0.01 and right.shape_notes() == []
    assert "leftover shape: residual ratio" in right.table()
    # rows in any order: the check sorts by the variable (shuffled rows hold out other
    # points, so the fit and the ratio move a little, not to a wrong-equation value)
    k = np.random.default_rng(1).permutation(len(t))
    shuffled = en.fit("u_t = -V*u/(K + u)", {"t": t[k], "u": u[k]}, models=["equation_fit"],
                      verbose=False)
    assert shuffled.shape["ratio"] == pytest.approx(right.shape["ratio"], rel=0.05)
    assert shuffled.shape_notes() == []


def test_leftover_shape_says_when_it_is_not_run():
    t, u = oscillator(40, noise=0.01)
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["equation_fit"], verbose=False)
    assert r.shape["status"].startswith("not run: 40 points") and r.shape_notes() == []
    assert "leftover shape: not run: 40 points; it needs at least 50." in r.table()
    t, u = oscillator(60, noise=0.01)
    t = np.repeat(t[::2], 2)
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["equation_fit"], verbose=False)
    assert "repeat" in r.shape["status"]
    # without a classical fit there is nothing to check
    t, u = oscillator(60, noise=0.01)
    assert en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["poly"], verbose=False).shape is None


def test_shape_note_from_a_stored_result():
    from equationnet.fit import Result
    from equationnet.parse import parse_equation
    eq = parse_equation("u_t = -k*u", target="u", indep=["t"])
    shape = {"status": "ok", "ratio": 5.0, "p": 1e-4, "n": 100, "var": "t"}
    r = Result(eq, "random", 120, 30, _note_cands(1.0), shape=shape)
    assert len(r.equation_notes()) == 1 and "residual ratio 5" in r.equation_notes()[0]
    assert Result(eq, "random", 120, 30, _note_cands(1.0), shape={**shape, "p": 0.2}).equation_notes() == []


# ---- rules: signs and ranges built into the classical fit --------------------

def test_rules_are_obeyed_and_change_nothing_when_already_met():
    t, u = oscillator(noise=0.01)
    free = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["equation_fit"], verbose=False)
    ruled = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["equation_fit"],
                   rules={"c": ">0", "k": (1, 10)}, verbose=False)
    p0, p1 = free.candidates["equation_fit"].params, ruled.candidates["equation_fit"].params
    assert p1["c"] > 0 and 1 < p1["k"] < 10
    assert abs(p1["k"] - p0["k"]) < 1e-3 and abs(p1["c"] - p0["c"]) < 1e-3
    assert np.isfinite(ruled.candidates["equation_fit"].param_se["k"])


def test_a_range_is_a_wall_not_a_penalty():
    t = np.arange(0, 20.0)                     # spring k = 4 sampled once per time unit:
    u = np.cos(2 * t)                          # k = 68.6 passes through the same points
    r = en.fit("u_tt + k*u = 0", {"t": t, "u": u}, models=["equation_fit"],
               rules={"k": (40, 100)}, verbose=False)
    k = r.candidates["equation_fit"].params["k"]
    assert 40 < k < 100 and abs(k - (2 + 2 * np.pi) ** 2) < 0.1


def test_a_range_edge_is_reported():
    t, u = oscillator(noise=0.01)
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["equation_fit"],
               rules={"k": (5, 10)}, verbose=False)
    c = r.candidates["equation_fit"]
    assert abs(c.params["k"] - 5) < 0.01 and "end of the range you stated" in c.note


@pytest.mark.parametrize("bad, msg", [
    ({"q": ">0"}, "not an unknown constant"),
    ({"k": ">=0"}, 'a rule is ">0"'),
    ({"k": (5, 1)}, "low < high"),
    ("k>0", "must be a dict"),
])
def test_bad_rules_are_errors(bad, msg):
    t, u = oscillator()
    with pytest.raises(ValueError, match=msg):
        en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["equation_fit"], rules=bad,
               verbose=False)


def test_rules_and_known_on_one_constant_is_an_error():
    t, u = oscillator()
    with pytest.raises(ValueError, match="known= already fixes"):
        en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, known={"k": 4.0}, rules={"k": ">0"},
               models=["equation_fit"], verbose=False)


def test_rules_on_a_pde_are_refused_in_words():
    with pytest.raises(ValueError, match="one variable only"):
        en.fit("u_t = D*u_xx", heat(), rules={"D": ">0"}, models=["equation_fit"], verbose=False)


def test_rules_say_which_models_they_do_not_limit():
    t, u = oscillator(noise=0.01)
    # with an unknown function the PINN can still be returned, so the note says the rules
    # do not limit it
    r = en.fit("u_tt + c*u_t + f(u) = 0", {"t": t, "u": u}, models=["equation_fit", "pinn"],
               rules={"c": ">0"}, config={"pinn": FAST["pinn"]}, verbose=False)
    assert any("built into the classical fit only" in n and "PINN" in n for n in r.notes)
    # without one the PINN is a yardstick (never returned), so there is nothing to warn about
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["equation_fit", "pinn"],
               rules={"k": ">0"}, config={"pinn": FAST["pinn"]}, verbose=False)
    assert r.candidates["pinn"].yardstick
    assert not any("built into the classical fit only" in n for n in r.notes)


# --- P1 amendment A1: PINN and physics polynomial are yardsticks where the classical fit applies

def test_yardstick_is_never_returned_but_counts_in_the_incomplete_check():
    from equationnet.fit import Candidate, Result
    from equationnet.parse import parse_equation
    eq = parse_equation("u_t = -k*u", target="u", indep=["t"])
    noise = 0.05 * np.random.default_rng(5).standard_normal(30)

    def cand(name, errors, uses, yard=False):
        c = Candidate(name, name, uses, train_rmse=0.05, yardstick=yard)
        c.fold_errors = [errors]
        c.holdout_rmse = float(np.sqrt(np.mean(errors ** 2)))
        c.params = {"k": 9.0} if uses else {}
        return c

    cs = {"pinn": cand("pinn", noise, True, yard=True),
          "equation_fit": cand("equation_fit", 3.0 * noise[::-1], True),
          "nn": cand("nn", 4.0 * noise, False)}
    r = Result(eq, "random", 120, 30, cs)
    assert r.ranked[0].name == "pinn" and [c.name for c in r.answers] == ["equation_fit", "nn"]
    assert r.best.name == "equation_fit" and "pinn" not in {c.name for c in r.tied}
    assert Result(eq, "random", 120, 30, cs, pick="lowest").best.name == "equation_fit"
    notes = r.equation_notes()
    assert len(notes) == 1 and "training penalty" in notes[0]       # the yardstick is the evidence
    row = [line for line in r.table().splitlines() if line[:1].isdigit() and " pinn " in line][0]
    assert "yardstick, not an answer" in row and "k=" not in row      # its constants are not shown
    # without the mark (the old behaviour) the PINN is returned
    old = {k: Candidate(**{**c.__dict__, "yardstick": False}) for k, c in cs.items()}
    assert Result(eq, "random", 120, 30, old).best.name == "pinn"
    # only yardsticks: nothing to return, said in words
    with pytest.raises(RuntimeError, match="only yardsticks"):
        Result(eq, "random", 120, 30, {"pinn": cs["pinn"]}).best


def test_yardsticks_marked_only_where_the_classical_fit_applies():
    t, u = oscillator(30, noise=0.01)
    r = en.fit("u_tt + c*u_t + k*u = 0", {"t": t, "u": u}, models=["equation_fit", "pinn", "poly_physics"],
               config=FAST, verbose=False)
    assert r.candidates["pinn"].yardstick and r.candidates["poly_physics"].yardstick
    assert not r.candidates["equation_fit"].yardstick and r.best.name == "equation_fit"
    # an unknown function: the classical fit's cubic is a guess too, so no yardsticks
    r2 = en.fit("u_tt + c*u_t + f(u) = 0", {"t": t, "u": u}, models=["pinn"], config=FAST, verbose=False)
    assert not r2.candidates["pinn"].yardstick
    # a PDE: unchanged this round
    r3 = en.fit("u_t = D*u_xx", heat(), models=["pinn"], config=FAST, verbose=False)
    assert not r3.candidates["pinn"].yardstick
