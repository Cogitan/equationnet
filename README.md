# equationnet

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24570010.svg)](https://doi.org/10.5281/zenodo.24570010)

Type a differential equation and give it your data. equationnet trains six simple
models: three that use the equation and three data-only baselines. It ranks them
by their error on points they never saw, and gives you each model as a standalone
script. You can add models of your own to the comparison. New in 1.4.0: a system of
two to four equations, one per measured quantity, such as predator and prey (see
"Systems of equations").

No code needed:

```
pip install equationnet
equationnet
```

That starts a guided session in the terminal. It asks for your data file, a CSV that
you can drag into the window. Then it asks which column you measured, which is time,
and which equation to test: a starter such as logistic growth or the heat equation,
or your own. It trains the six models and says in plain words whether the equation helped,
with the fitted constants. Then it can save the returned model, or all six, as
scripts, predict at new times, or try another equation on the same data. Arrow keys
and Enter choose (with answers piped in, it shows numbered menus instead); Esc or
Ctrl-C leaves.

From Python:

```python
import equationnet as en

data = en.example_data("spring")     # the shipped example CSV (columns t, u); or your own file
result = en.fit("u_tt + c*u_t + k*u = 0", data)
print(result)                        # the verdict, then the table; in a notebook, just `result`
result.constants                     # {"c": (0.324, 0.015), "k": (4.029, 0.043)} (rounded): value, standard error
result.best.predict([12, 14])        # predictions at t = 12 and 14
result.best.save("best_model.py")    # a standalone script: numpy + scipy/torch only
```

```
verdict:   no sign your equation is wrong: the classical fit is within the noise of the lowest held-out error; the leftover-shape check did not run (40 points; it needs at least 50).
           Not proof it is complete: a small missing term can hide in the noise, and a constant you know from elsewhere is the best cross-check.
           Against no equation: the data cannot tell whether it helps (tied with Polynomial (data only) on the held-out points).
constants: c=0.324+-0.015, k=4.029+-0.043  [+- is one standard error, if the equation is exactly right]
returned:  Equation fit (classical) (result.best): the lowest held-out error.

equation: u_tt + c*u_t + k*u = 0
          target u(t); fit c, k
split: random, 32 points to train, 8 held out

rank model                              held-out error    time   fitted
-----------------------------------------------------------------------
1  y PINN (neural network + equation)           0.0571    2.7s   yardstick, not an answer
2  y Polynomial + equation                     0.05727    2.5s   yardstick, not an answer
3  = Equation fit (classical)                  0.05754   11.8s   c=0.324+-0.015, k=4.029+-0.043
4  = Polynomial (data only)                    0.05869    0.0s   -
5  = Smoothing spline (data only)              0.08111    0.4s   -
6    Neural network (data only)                 0.2913    1.4s   -

best: Equation fit (classical). Held-out error is the RMS error on data the models never saw.
=     3 models are within the noise of the lowest error on these 8 held-out points, so the data cannot tell them apart.
      The lowest is also the one the equation constrains most.
y     PINN (neural network + equation) and Polynomial + equation: yardsticks, never returned. The equation is only a training penalty there, so the curve need not solve it; only the classical fit's curve is a solution of your equation. Shown to compare, and used in the incomplete check.
leftover shape: not run: 40 points; it needs at least 50.
+-: one standard error, if the equation is exactly right (a wrong or approximate equation can be off by more).
```

(The example, also `examples/spring.csv` in the repository: 40 noisy points of a damped spring, true c = 0.3, k = 4,
noise standard deviation 0.05. The full output is recorded in `examples/spring_output.txt`
(the held-out errors match the earlier record, `bench/stages/stage_d_results.json`, except the
smoothing spline's, which changed in 1.4.0: see "Limits in this version");
`fit` also prints one progress line per model first. Times vary from run to run, and so does
the neural network's error a little.)

### Writing the equation

Derivatives of the measured column `u`: `u'`, `u''` (or `du/dt`, `d2u/dt2`) for one
variable; `u_t`, `u_xx` for several. Write every multiplication (`k*u`); powers are `^`.
Functions such as `exp`, `sin` and `log`, and `pi`, are math; any other name that is not a
data column is a constant to fit, such as `k` or `Ta` (unless you give its value in
`known=`). `f(u)` is a function you don't know, learned from the data. Examples:
`u' = -k*(u - Ta)`, `u_t = r*u*(1 - u/K)`, `u'' + c*u' + k*u = 0`, `u_t = D*u_xx`,
`u_t = f(u)`. The full table is in "Writing equations" below.

### Your own data

Use your CSV's own column names; tell equationnet which column the equation's `u` is.
`examples/coffee.csv` is a simulated cooling curve (Newton's law, room temperature 21.5,
k = 0.0011 per second, 0.2 degree noise; `examples/make_coffee.py`):

```python
result = en.fit("u' = -k*(u - Ta)", "examples/coffee.csv", columns={"u": "temp_C"})   # header: time_s,temp_C
result.constants      # the classical fit's constants: {"Ta": (21.61, 0.07), "k": (0.001104, 4.6e-06)} (rounded)
result.checks()       # which equation checks ran, and what each found
result.residuals()    # data minus the classical fit, in order of time: plot "leftover" against "t"
```

or, in the terminal:

```
equationnet fit "u' = -k*(u - Ta)" examples/coffee.csv --columns u=temp_C --residuals leftover.csv
```

(Output recorded in `examples/coffee_output.txt`.)

With one time column, `u'` reads it as `t` whatever it is called, and `temp_C' = ...` works
too (the equation names the measured column). Units in the header, as in `t (s)`, are read
as the name before them. Columns the equation does not use (an id, a label, a second
sensor) are left out, and the table names them; if leaving one out would make the same
`t` appear more than once, it stops instead, since `u` then seems to depend on that
column. In an equation with one variable and no column of that name, the only column that
always increases is read as that variable; if several do, the one named like a time
(such as `time_s` or `t_ms`). The table says how it read each
of these. Write every
multiplication (`k*u`, not `ku`); `du/dt`, `d2u/dt2`, `e^x` and `Exp(x)` are read as `u_t`,
`u_tt`, `exp(x)` and `exp(x)`, and the table says so.

### Reading the output

- `verdict:` first, does the equation fit your data? "Looks incomplete" means one or both
  of the two checks below fired. "No sign your equation is wrong" means neither fired, and
  it says which ran: that is not proof. "Not checked" means neither check could run (too
  few points, say), and "your equation itself was not checked" means the classical fit did
  not run. Then, does it beat no equation (a data-only model)?
- `constants:` the classical fit's constants with one standard error, and a tag saying when
  not to trust them (the equation looks incomplete, or a constant is not pinned down).
- `learned:` for an unknown function such as `f(u)`, what it came out as over the range of
  your data (`result.learned()`, `--learned FILE`).
- `returned:` the model `result.best` gives you, and why.
- The table ranks the models by held-out error: the RMS error, in your measured column's
  units, on points no model trained on; lower is better. `=` marks models the data cannot
  tell apart, `y` a yardstick (shown, never returned), `+-` one standard error.

When the data cannot pin a constant down, a line says so. For example, on five of
the six points of NIST's biochemical oxygen demand data (`u_t = k*(L - u)`, random
split):

```
not pinned down: L: poorly determined: set to half or one and a half times its value (243.8), the classical fit refits the data as well. If you know it, pass known={'L': ...}. ...
not pinned down: k: consistent with 0 (classical fit 0.2214 +- 0.12): the data cannot tell it from zero. If you know it, pass known={'k': ...}. ...
```

NIST certifies L = 213.8 +- 12.4 and k = 0.547 +- 0.105 from all six points with the
start value fixed at zero. equationnet also fits the start value, and with five
points both come out flagged: L poorly determined, k consistent with zero.

When the equation models that score the same, together with the classical fit,
give values more than 10% and more than two standard errors apart for a constant
the classical fit does pin down, a separate "models disagree" line says so.

When the equation itself looks incomplete, a line says that too. The classical fit
follows the equation exactly. If another model beats it on the held-out points by more
than the noise and by at least 1.5x in held-out error, that is a sign that the equation
leaves something out, or that the classical fit missed its best constants. One example is
Michaelis-Menten elimination, `u_t = -V*u/(K + u)`, typed as `u_t = -k*u`. The data are
150 points with 1% noise, and the models are `["equation_fit", "poly", "spline"]` (the
test `test_incomplete_equation_is_flagged_and_the_complete_one_is_not`):

```
equation may be incomplete: the classical fit, which follows the equation exactly, has held-out error 0.3391; Polynomial (data only) has 0.05506, lower by more than the noise. ...
```

It was validated on simulated one-variable ODEs with the default models. The 1.5x margin
was set on the benchmark records and checked on a development run of these same cases.
The validation reran them on new noise (seeds never used before), with the bar committed
before the run:
- With six right equations, it warned in 0 of 72 fits.
- With five wrong ones (a missing term or the wrong shape), it warned in 19 of 30 fits at
  150 points with 1% noise, and in 6 of 30 fits at 50 points with 5% noise.

A second check needs no noise level: it looks at the shape of the leftover error, not its
size. The classical fit's residuals (data minus its curve, on all points, in order of the
variable) are compared with their own point-to-point jumps:
`R = mean(res^2) / (0.5 * mean(diff(res)^2))`. Independent noise jumps randomly between
neighbors, so R is about 1. A missing term leaves a smooth trend in the residuals,
neighbors are alike, and R is large. The residuals are shuffled 9,999 times (fewer above
5,000 points), with a fixed seed so the same data always give the same answer. That shows
how large R gets for shapeless residuals of exactly that size. When fewer than 1% of the
shuffles reach the real R, the line
"equation may be incomplete: the classical fit's leftover error ... has a shape that
independent noise does not" appears. Otherwise the table shows
`leftover shape: residual ratio ..., p = ...`, or why it was not run. The numbers are in
`Result.shape`; the warning is also in `Result.equation_notes()` and `Result.shape_notes()`.

It was validated on the same simulated ODEs at 50 and 150 points with independent
Gaussian noise (`research/only-real-answers/round2/`, PREREG-R2.md and RESULTS-R2.md). The
bars were committed before this check was run on any of the seeds. Seeds 3001-3003 and
4001-4003 had been used by earlier checks with the same fit; 7001-7003 had not.
- Right equations: warned in 0 of 108 fits (three seed sets, two sizes).
- Wrong equations: warned in 25, 25 and 24 of 30 per seed set (all 15 at 150 points
  with 1% noise; 9 or 10 of 15 at 50 points with 5% noise). On the first seed set
  (3001-3003) the 1.5x line warned on 18 of the same 30 datasets (counting a warning on
  either split), and a check against a noise level estimated from the data caught 15.
- Checked again at the default holdout on seeds never used before, 8001-8003
  (`BUILD-CHECK.md` there): 0 of 36 right-equation fits warned, 26 of 30 wrong ones.
  Rerun on the 1.3.0 code, same seeds: all 66 results identical.

**It cannot tell a missing term from correlated noise.** If each noise value leans toward
the one before (a filtered or oversampled signal, slow drift), neighboring residuals are
alike even when the equation is right. With a lag-one correlation of 0.2 it warned in 2 of
3 noise draws at 150 points (all six right equations each time, 12 of 18 fits) and in none
at 50 points. That was tested with 2% of the points held out, not the default. The warning
says so. Plot
the residuals against the variable: a smooth trend is a missing term, a fine ripple is
likely correlated noise.

No line does not mean the equation is complete. With little or noisy data, a missing
term hides in the noise. Linear drag typed for quadratic drag was caught in only 1 of 6
fits at 150 points; in the others the classical fit lost by less than 1.5x or was tied
(TESTPLAN.md, "1.2.0").

## Systems of equations

New in 1.4.0. Give two to four equations, one per measured quantity, each with that
quantity's highest derivative in time:

```python
data = en.example_data("predator_prey")    # simulated rabbits R and foxes F (columns t, R, F)
result = en.fit(["R' = a*R - b*R*F", "F' = c*R*F - d*F"], data)
print(result)
result.constants                           # {"a": (1.008, 0.0076), "b": (0.1002, 0.0007), ...} (rounded)
result.predict([16, 17])                   # {"t": ..., "R": ..., "F": ...}
```

or, in the terminal, with each equation in its own quotes:

```
equationnet fit "R' = a*R - b*R*F" "F' = c*R*F - d*F" examples/predator_prey.csv
```

```
verdict:   no sign your system is wrong: the classical fit is within the noise of the lowest held-out error, and its leftover error looks like noise in R, F.
           Not proof it is complete: a small missing term can hide in the noise.
           Against no equations: they help; the best data-only model (Smoothing spline (data only)) is off by 1.3 times as much.
constants: a=1.008+-0.0076, b=0.1002+-0.0007, c=0.07459+-0.00054, d=1.488+-0.012  [+- is one standard error, if the equations are exactly right]
returned:  Equation fit (classical) (result.best): the lowest held-out error.

equations: R' = a*R - b*R*F
           F' = c*R*F - d*F
           targets R(t), F(t); fit a, b, c, d
split: random, 80 times to train, 20 held out
noise levels: R 0.56, F 0.308 (estimated from differences between neighboring points, all rows, before the split)

rank model                          held-out          R          F    time   fitted
-----------------------------------------------------------------------------------
1    Equation fit (classical)           1.11     0.6456      0.327   28.8s   a=1.008+-0.0076, b=0.1002+-0.0007, c=0.07459+-0.00054, d=1.488+-0.012
2    Smoothing spline (data only)       1.49     0.6827     0.5314    0.2s   -
3    Neural network (data only)         1.51     0.6952     0.5328    2.8s   -
4    Polynomial (data only)             5.77       1.88      2.291    0.0s   -

held-out: RMS error on data the models never saw, all quantities together, in noise units (1 = the noise); then each quantity's in its own units.
leftover shape (R): residual ratio 0.875, p = 0.9 (alpha 0.005): looks like noise.
leftover shape (F): residual ratio 0.98, p = 0.54 (alpha 0.005): looks like noise.
which equation (each fitted alone, the others as measured): not run: the system checks found nothing to place.
+-: one standard error, if the equations are exactly right (each quantity weighted by its own leftover error).
```

(The example: Lotka-Volterra with a = 1, b = 0.1, c = 0.075, d = 1.5, 100 points on t from 0
to 15, noise standard deviation 0.5 on R and 0.3 on F; `examples/make_predator_prey.py`.
The block is what `print(result)` shows, recorded in `examples/predator_prey_output.txt`.
`fit` prints one progress line per model first. The command line shows the same without
"(result.best)".)

How it differs from one equation:
- **One fit for all the equations.** The classical fit solves them together and fits every
  constant and every start value at once by least squares. Each quantity's leftover error
  is divided by its noise level, so a quantity counted in thousands does not drown one
  counted in units. The fit is then redone once with each quantity weighted by its own
  leftover error from the first fit, and the constants and `+-` come from that refit.
- **Noise levels.** Give them if you know them (`noise={"R": 0.5, "F": 0.3}`, or
  `--noise R=0.5 F=0.3`). Otherwise they are estimated from differences between
  neighboring points, which needs at least 50 rows at evenly spaced times. With fewer rows
  or uneven times each quantity is scaled by its spread instead, and a note says the
  weighting is rough.
- **Models.** The classical fit and the three data-only baselines (polynomial, smoothing
  spline, neural network), each baseline fitted to each quantity on its own. The PINN and
  the physics polynomial do not apply to systems in this version. The table gives the
  held-out error of all quantities together in noise units (1 = the noise), then each
  quantity's in its own units. Ties work as for one equation.
- **Checks.** The 1.5x line works as for one equation, on the error in noise units. The
  leftover-shape check runs on each quantity, with the 1% line split over the quantities.
  When either warns, "which equation" runs (at 50 points or more): each equation is fitted
  alone with the other quantities taken as measured (smoothing splines through their
  data), and the ones that still fit badly are named. It never runs on its own, because
  fitted alone a right equation can inherit the splines' errors.
- **Points before the first training time.** If a held-out point comes before the first
  time the fit trains on and the equations cannot be solved back to it (some equations
  blow up backwards in time), that point is left out of every model's score and a note
  gives how many and when. The classical fit's predictions there are NaN. A single
  equation instead moves its start earlier (see "Limits in this version").

How well it works (`research/systems/`: PLAN.md has the bars, frozen before the validation
run; RESULTS.md the results). Six right systems: predator-prey, an SIR epidemic, two
coupled oscillators, a two-step decay chain, the FitzHugh-Nagumo neuron, and a
three-equation linear system kept out of all development. Six wrong ones: five fit data
from a richer truth (prey crowding, an unmeasured exposed stage, a hardening spring,
saturating decay, an extra nonlinear term) with the right system's equations, and one fits
the neuron's own data with a simplified first equation. 150 points with 1% noise and 50
points with 5%, on seeds never used before. The validation and the first recheck ran with
the smoothing spline as it was before 1.4.0; the second recheck ran on the 1.4.0 code.
- The classical fit finished and found the best fit (checked against the same fit started
  at the true constants) in 35 of 36 runs. The miss was a fit blanked by a failed backward
  solve. It was fixed afterwards and rechecked on 36 new runs: 36 of 36.
- Error bars, from 20 seeds per system at 150 points and 1% (classical fit only): the
  truth fell outside 1.96 standard errors no more often than the bar allowed (the 99th
  percentile of chance at 5%) for every system. For example, 5 of 140 for the
  three-equation system against a bar of 14.
- Wrong systems at 150 points and 1%: a warning in 18 of 18 runs, and "which equation"
  named the listed equation and no other in 17 of 18. At 50 points and 5%: 13 of 18 warned.
  On the 1.4.0 code (second recheck, new seeds): 18 of 18 and 12 of 18.
- Forecasts (the last 20% held out, 150 points and 1%), right systems: the classical fit
  was within 1.5 noise units in 18 of 18 runs and beat the best data-only model in 18 of
  18, in the validation and again on the 1.4.0 code. **Beating the data-only models on a
  forecast does not make a system right:** the wrong systems beat them in 7 of 18
  forecasts too (9 of 18 on the 1.4.0 code), because the polynomial, spline and network
  extrapolate badly. None of the wrong systems came within 1.5 noise units.
- False alarms on right systems: 0 of 36 in the validation, 0 of 36 in the first recheck,
  3 of 36 in the second (the 1.4.0 spline recheck, `research/spline-fix/`): 3 of 108 in all.
  See "Limits in this version" for those three.
- Median time of a default fit at 150 points: 5 to 37 s for the right systems. On the wrong
  systems "which equation" also runs; the slowest three had medians of 56 to 152 s.

## Why it exists

A physics-informed neural network (PINN) writes a known equation into a network's
training. There are good libraries for it (DeepXDE, PINA, NeuroDiffEq, NVIDIA
PhysicsNeMo, NeuralPDE.jl). equationnet asks a different question: given an
equation and some data, which simple model should you use?

A PINN is not always the answer. On several forward problems, PINNs did not
outperform the finite element method in solution time or accuracy in Grossmann et
al. (IMA J. Appl. Math. 89, 143 (2024), doi:10.1093/imamat/hxae011). The finite element method plus an optimizer mostly beat them on
noisy inverse problems in Jekic et al. (2025 preprint, arXiv:2509.20191). So by
default equationnet trains the classical fit and data-only baselines next to the
equation-based networks, and lets held-out data rank them.

## The models

| name | in the table | what it is | uses the equation |
|---|---|---|---|
| `equation_fit` | Equation fit (classical) | SciPy solver + least squares on the unknowns (no network) | yes |
| `poly_physics` | Polynomial + equation | Chebyshev polynomial trained on data + equation | yes |
| `pinn` | PINN (neural network + equation) | small neural network trained on data + equation | yes |
| `poly` | Polynomial (data only) | polynomial, degree chosen by cross-validation | no |
| `spline` | Smoothing spline (data only) | smoothing spline, smoothness chosen by cross-validation (one variable) | no |
| `nn` | Neural network (data only) | neural network on the data only | no |

When a model cannot handle an equation, the table says why in words.

**Only the classical fit's curve solves your equation.** The PINN and the physics
polynomial hold it only as a training penalty, so their curves can bend away from
it. Where the classical fit applies (one variable, no unknown function), they are
**yardsticks**: scored and shown (marked `y`, constants hidden), never returned and
never used for the constant warnings. They still count in the "equation may be
incomplete" check, where a curve that bends away from the equation and fits better
is evidence that the equation misses something. Before this change one of them was
returned in 7 to 14 of every 66 simulated datasets (four runs), mostly on wrong
equations. The exact solution with its own constants fit the held-out points worse
than its curve did: by a median of 1.08 to 1.27 times, and 1.24 to 1.41 times on
the wrong equations (research/only-real-answers/p1/RESULTS-P1.md). For PDEs and
equations with an unknown function they can still be returned, as before.

## Writing equations

| you type | meaning |
|---|---|
| `u_t`, `u_xx`, `u_xt` | partial derivatives of the target (one letter per variable) |
| `u'`, `u''` | derivatives when there is one variable |
| `^` or `**` | powers |
| `sin cos tan exp log sqrt tanh abs pi` | math (also `ln`, `log10`, `log2`, `asin`/`arcsin` and the other inverse and hyperbolic functions, `sec`, `csc`, `cot`, `erf`, `erfc`) |
| `f(u)` | an unknown function of one argument, learned from the data |
| any other name that is not a data column | a constant: fitted, unless you pass it in `known={...}` |

Functions that are not smooth or take two arguments (`sign`, `max`, `min`, `floor`,
`atan2` and similar) stop with a message instead of being learned.

Examples: `u_t = r*u*(1 - u/K)`, `u_t = D*u_xx`, `u_t + u*u_x = nu*u_xx`,
`u'' + c*u' + f(u) = 0`.

The data needs one column per variable plus the target (default `u`). Once the variable
columns carry the equation's letters (or one variable can be found as above), columns the
equation does not use are left out and the table says which, unless that would make the
same point appear more than once.

## Options

```python
en.fit(equation, data,
       target="u",               # target column
       known={"k": 4.0},         # constants you already know
       rules={"c": ">0", "L": (1, 10)},   # signs and ranges you know (classical fit)
       models=["equation_fit", "pinn"],   # default: all; can include your own (below)
       split="random",           # or "forecast": hold out the end in time
       holdout=0.2, seed=0,
       cv=1,                     # see "How models are scored"
       predict_at={"t": [12, 14]},   # where you will want predictions (e.g. the future)
       pick="simplest",          # or "lowest"; see "How models are scored"
       config={"pinn": {"steps": 1000}})
```

`predict_at` matters for forecasting. The PINN and the physics polynomial also
enforce the equation over the range spanned by the data and those locations
(never their values, which you don't have). The classical ODE fit tries to start
its solve at the earliest of these locations and the data, so that predictions there
run forwards (see "Limits in this version" for when it cannot).

`rules` states a sign (`">0"`, `"<0"`) or a range (`(lo, hi)`) for a constant.
It is built into the classical fit, never a penalty. The fit works on an
unrestricted number and rebuilds the constant from it (`exp` for a sign, a squashed
curve for a range), so every value it can return obeys the rule. When a
constant ends at the edge of a stated range, the table says so. Equations in one
variable only, so far.

`config` sets per-model options: `steps` and `lbfgs` for `pinn`, `poly_physics`
and `nn`; `collocation` for `pinn` and `poly_physics`; `degree` for
`poly_physics`. A setting the model does not use is an error, never silently
ignored.

Models run in a fixed order (polynomial, spline, classical fit, physics
polynomial, data-only network, PINN, then any of your own), and each prints its
result as it finishes.

## Your own model

Put your own model in the same table. Anything with `fit(X, y)` and `predict(X)`
that `copy.deepcopy` can copy works (tested with scikit-learn estimators and plain
classes), and so does a plain function `predict(X)` that needs no training:

```python
result = en.fit("u_tt + c*u_t + k*u = 0", en.example_data("spring"),
                models=["all", my_model, en.custom(other_model, name="gp")])
```

`X` has one column per variable, in the data's column order (the target left out),
and `y` is the target. A fresh copy of your model is trained for every held-out
split, on the same points as the built-in models, and scored on the same held-out
points. Your object itself is not changed.

A model is named after its class, a function after its name, and a lambda or
another callable with no name `your_model_1`, `your_model_2`, ... by position. To name it yourself, use
`en.custom(model, name=...)`: letters, digits, `_` or `-`, starting with a letter
or `_`, at most 40 characters (the same rule applies to the automatic names). A name
may not repeat another model's, built-in names included. `result.save_scripts("scripts/")` saves every model's script,
yours included.

What equationnet does not know about your model, it says rather than guesses:

- **Ties.** On a tie with a built-in model, the built-in one is returned, because
  equationnet cannot see how much your model is constrained. In the tie order,
  yours come after every built-in model, and those you mark as using the equation
  come first among yours. The table says so when yours had the lowest error, and
  `pick="lowest"` returns it anyway.
- **Constants and standard errors.** Constants are shown if your model has a
  `fitted_params()` method, standard errors if it has `uncertainty()`; both return
  `{name: value}`. They are kept out of the "not pinned down" and "models
  disagree" checks, since your `c` need not be the equation's `c`.
- **Uses the equation?** Your model counts as data-only unless you say otherwise:
  `en.custom(model, uses_equation=True)`.
- **Noise level.** Your model's training error is never used as the noise level
  in the tie rule, and where a model of yours is involved the rule leans toward
  the built-in models both ways. A built-in model is judged as under "Ties" below,
  whichever model is lowest: within the noise level capped at an upper confidence
  bound from the lowest model's held-out errors. So built-in models that all fit
  badly do not tie with a far better model of yours. On few held-out points a
  built-in model several times worse still can: up to about 4 times on 5 points,
  4.8 times on 4 and 12 times on 2. A model of yours counts as tied with the lowest
  through the two-standard-error test, as any model does. It also counts as tied
  within a noise level capped at the lowest model's own held-out RMS error: up to
  about 1.6 times it on 5 points and 1.3 times on 24. So the `=` marks can skip a
  model of yours that is closer than tied built-in models. The table then says so
  (with `cv` above 1, only when yours is below the largest tied built-in error both
  in the table's error and in the error pooled over folds that ties use).
- **Script.** The saved file for your model is a stub: its class, its
  parameters if it reports them (`get_params()`, as scikit-learn models do), and
  how it was trained and called. equationnet cannot write out code it did not
  write.

A model of yours that fails (raises, returns the wrong number of values, or returns
NaN) gets a `failed:` line in the table, and the other models still run.

## How models are scored

- **Default** (`cv=1`): one held-out split (`holdout`, default 20%). Models are
  trained on the other 80% and ranked by their error on the 20%.
- **Cross-validation** (`cv=5`, or `cv="auto"` for only under 50 points): 5 folds
  for `split="random"`, or forecast origins for `split="forecast"`. A forecast
  origin trains on everything before a cut and scores the next 20% of the distinct
  times. Earlier origins step back a whole window, so no point is scored twice.
  Models are ranked by the mean over folds, then every model is retrained on all
  your data. Every model is trained once per fold and once more on all the data,
  so it is off by default. `cv="auto"` uses 5 folds (random) or 3 forecast origins.
- **Ties** (`pick="simplest"`, the default): models whose mean squared held-out
  error is within two standard errors of the lowest one's are marked `=` as tied.
  So is a model whose error is no larger than measurement noise alone would give on
  that many held-out points (97.5% of the time). The noise level is the smallest
  training error of the built-in data-only models, which assume no equation. It is
  capped at an upper confidence bound on the noise from the lowest model's held-out
  errors (97.5% for one model chosen beforehand, somewhat less for the lowest of
  several): 2.45 times their RMS on 5 points, 1.39 times on 24. If none of the data-only models
  ran, this second test is off (models of your own: see "Your own model"). Among
  the tied models, the one the equation constrains most is returned: the classical
  fit, then the physics polynomial, then the PINN (where they are not yardsticks),
  then the data-only models, then models of your own. Yardsticks are left out of
  the tie. The table says when this happened and what `pick="lowest"`
  would return.
  - Applying the cap when a built-in model is lowest is new in 1.1 (1.0.0 applied
    it only when a model of yours was lowest). When all the data-only models fit
    badly, their training error is their misfit, not the noise, and 1.0.0 marked
    built-in models many times worse than a built-in lowest as tied. On a fast
    oscillation with 120 points (20 seeds, TESTPLAN.md stage A run 6), 1.0.0 put
    five or six models in the tie in every run, the worst at about 50 times the
    lowest error. 1.1 put none besides the lowest. The returned model was the same
    in every run. With 25 points (5 held out) neither rule tied anything with the
    lowest, and in stage A's 84 runs it changed no tie and no pick.
  - The cap still lets a model tie at up to about 1.8 times the lowest error on 24
    held-out points, 4 times on 5, 4.8 times on 4 and 12 times on 2, so check the
    held-out errors, not only the `=` marks.
  - A known weakness, not fixed: on very small data a data-only model can pass
    almost exactly through its training points, so the noise level comes out well
    below the true noise and the test does not fire. In stage A run 5 that was behind
    four of the six picks more than 3 times worse than the truly best model,
    including the worst. In run 6 it was behind one of six (see "How well it
    works").
- **Small held-out sets.** With a handful of held-out points no rule can always
  tell close models apart, and the returned model can be several times worse than
  the best one (see "How well it works"). Treat the ranking as a guide, and use
  `cv=5` or more data when it matters.

No data yet? `en.generate("u_t = D*u_xx", "pinn")` returns the training script
for one model.

Command line. `spring.csv` is the example; this prints its path:

```
python -c "import equationnet as en; print(en.example_data())"
```

`future_times.csv` is a CSV with the variable columns, here `t`:

```
equationnet fit "u_tt + c*u_t + k*u = 0" spring.csv --split forecast --out scripts/
equationnet fit "u_tt + c*u_t + k*u = 0" spring.csv --cv 5 --predict-at future_times.csv
equationnet script "u_t = D*u_xx" --model pinn > train_pinn.py
equationnet models
```

## How it works

For each model equationnet renders a complete Python script from the equation,
runs that script, and gives you the same text. The script you save is exactly the
one that was scored. (For a model of your own the saved file is a stub; see "Your
own model".) Running it trains the model again on the data you give it, so
its numbers can differ slightly from the table's.

## Limits in this version

- It needs data. Pure forward solves with no measurements are not scored yet.
- One equation for one measured quantity, or a system of two to four (see "Systems of
  equations" and the limits below). Measured driving inputs (a room temperature that
  varies) are not supported yet. In a single equation, a data column that the equation
  uses but never differentiates is read as a second variable, and the table says so.
- Systems: ordinary differential equations in time only, one per measured quantity, each
  giving that quantity's highest derivative. Every quantity in the equations must be
  measured (an unmeasured stage, such as the exposed group of an SEIR epidemic, cannot be
  fitted), and every row needs every quantity at one time. No unknown functions, no models
  of your own, no PINN or physics polynomial, and no guided session: Python and the `fit`
  command only. Tested on simulated data with independent Gaussian noise only.
- Systems: the search can end in a nearby valley and say nothing. In 1 of 20 coverage fits
  of the FitzHugh-Nagumo system, two constants came out 10 and 13 standard errors from the
  truth and the leftover-shape check saw nothing (`research/systems/RESULTS.md`). In the
  1.4.0 recheck a predator-prey search missed at 50 points and 5% noise (two constants 17
  and 10 standard errors off); that time the checks warned, which on a right system counts as a
  false alarm. A suggestion, not a tested safeguard: compare the classical fit's held-out
  error with the data-only models' before trusting its constants. In that predator-prey
  run it was 6.9 noise units against the spline's 1.9.
- Systems: the leftover-shape check warned on two runs of the right three-equation linear
  system at 150 points (p 0.0006 and 0.0019 against a line of 0.0033), on fits whose
  constants were all within 2.6 standard errors of the truth. That system has now warned in 2 of 9 such
  runs, more than the check's own rate of about 1 in 100. Not explained yet.
- Systems: naming the equation ("which equation") is unreliable on the forecast split. On
  wrong systems it named the listed equation and no other in 4 of 18 forecast runs (17 of
  18 on the random split): judged on times outside its training window, nearly every
  equation fitted alone looks bad.
- Systems and single equations differ before the first training time: a single ODE moves
  its start earlier (below), while a system gives NaN there when its equations cannot be
  solved back, and leaves those held-out points out of every model's score.
- The smoothing spline (data only, one variable) picks its smoothness by 5-fold
  cross-validation since 1.4.0 (with fewer than 10 distinct values, SciPy's own choice as
  before). Up to 1.3.1 it was always SciPy's own search (SciPy 1.17 and 1.18), which on
  wavy data could not reach small enough values and came out far too smooth. The
  predator-prey example's rabbits scored 11 against a noise of 0.5; now 0.68.
- The new choice can come out too rough on a few dozen points. On the spring example (32
  training points) it nearly interpolates: 0.081 against a noise of 0.05 (1.3.1: 0.056).
  On the coffee example it scores 0.29 (1.3.1: 0.25). On forecasts it does worse than the
  old over-smooth spline, which extrapolated more gently: a median 1.52 times the old
  error on the fresh recheck datasets. Results recorded before 1.4.0 (stage A, the NIST
  data, the 1.2.0 and 1.3.0 validations, the systems validation) used the old spline.
  Recheck: `research/spline-fix/`.
- Standard errors (`+-` in the table) come from the classical fit only, or from a
  model of your own that reports them. The classical fit's assume the equation is
  exactly right, and an approximate equation can be off by more.
- The table warns "not pinned down" when a constant's standard error is infinite
  or more than half its value, or the constant is within two standard errors of
  zero. The classical ODE fit also moves each constant to half and to one and a
  half times its value and refits the rest; if it fits the data as well after
  either move (within the 95% chi-squared limit for one number), the constant is
  flagged too, however small its standard error. Read those lines before trusting
  a constant.
- The "equation may be incomplete" line compares the classical fit with the lowest
  model, yardsticks included. It is silent when it cannot tell: fewer than 3 held-out points, a gap under
  1.5x, a tie, or a classical fit that failed, does not apply, or was left out of
  `models`. Its silence is no
  proof the equation is complete. It was tested on simulated one-variable ODEs with
  the default models and one held-out split.
- The leftover-shape check runs on equations in one variable without an unknown
  function, with at least 50 points and no repeated values of the variable. It checks the
  classical fit's best constants, not every possible set: a fit stuck at poor constants
  also leaves a shaped residual, and the warning names that cause too. A misfit well below
  the noise on few points passes it: linear drag typed for quadratic drag, 50 points, 5%
  noise, was caught in 0 of 12 fits. It was tested at 50 and 150 points on simulated
  ODEs with independent Gaussian noise only. Its silence is no proof the equation is
  complete either.
- The 1.5x line is a size check, not a significance test. On average it fires only when the
  classical fit's misfit is at least about 1.1 times the noise RMS, however many points
  there are. With many points, a misfit well below the noise can still be statistically
  clear. A model comparison such as BIC (one exponential against two, say) detects it,
  and this line usually does not. For decays with 201 points and 3% noise, the expected
  held-out ratio is 1.13 for a two-exponential decay and 1.08 for a stretched one. BIC's
  expected preference for two exponentials is 47 and 24, above the usual 10 for "very
  strong". These are expected values; single fits scatter around them
  (`bench/incomplete/size_vs_significance.py`; TESTPLAN.md, "1.2.1").
- The classical solver handles one variable, or one space variable plus time in
  the form `u_t = F(u, u_x, u_xx)` with fixed-value edges.
- Classical ODE (ordinary differential equation) fit: a start read off the data
  (constants of any sign, screened over 24 orders of magnitude), plus 128 random
  guesses from 0.01 to 100. Each is scored with one solve, and the best 6 that
  differ get a full fit. Each guess also needs the start values (u and its
  derivatives at the first time). They are first read off a smooth curve through
  all the data and off a small polynomial through the first few points, whichever
  fits better, and are then fitted along with the constants. Second-order and
  higher equations (oscillators) also get a search on the first quarter of the time
  range, extended step by step to all of it. With the profile check above this
  makes their fits slower: in stage A, 1.25 to 1.8 times as long as before (a Duffing
  oscillator with 48 points took 22 to 43 s). On evenly spaced data
  a fast oscillation can pass through the same points as a slow one. When fits tie
  like that, the smoothest is returned and the table prints a note.
- Classical PDE (partial differential equation) fit: method of lines on 81 grid
  points with fourth-order differences. The start profile and edge values come
  from the smoothed data near the first time and at the two x edges. A correction
  to each (at every data x up to 25 points, 4 points in time) is fitted along with
  the constants, and the start profile always meets the edge values. The fit then
  checks itself on a grid twice as fine, up to 321 points, and adds any change left
  to the `+-`. The edge values are known only where there is data, so after the
  last training time they are held at their last fitted values. Before the first
  training time the fit returns its start profile. Neither is a prediction from the
  equation. The table notes it when the held-out points or `predict_at` reach past
  the training times (a forecast split, for example); a later call to `predict`
  prints nothing. With `cv` above 1 the returned model is retrained on all the
  data, so no note prints, though each forecast fold was scored with held edges.
- The classical PDE fit can stop in a wrong valley and still return ok. In stage A
  run 6, 1 of 20 advection-diffusion coverage fits gave D at about zero (true 0.02)
  with a training error 24 times that of a good fit
  (`bench/stageA/run6_refit_1204.json`). That harness fits the classical model
  alone, and its output flagged nothing but "D: consistent with 0" ("not pinned
  down"). In a normal run with all six models, a stuck fit can show as a held-out
  error far above the other models'. Not fixed: compare the classical fit's held-out error
  with the other models' before trusting its constants.
- When predictions are wanted before the first point the classical ODE fit trains
  on (a held-out first point, or `predict_at`), the solve normally starts there and
  runs forwards. If the data cannot place that earlier start (an equation that
  forgets its start quickly, like strong damping), the fit follows a guess and the
  table says so. If the start cannot be moved at all, the table says that the
  predictions before the first training point are solved backwards.
- Unknown functions take one argument. Classical fits treat them as cubics.
- For PDEs and equations with an unknown function, the PINN and the physics
  polynomial can still be returned, and their curves need not solve the equation
  exactly (the equation is a training penalty for them).
- No Gaussian process among the built-in models (you can pass one as your own
  model).
- Parsing uses SymPy, which evaluates text. equationnet refuses any character an
  equation does not need (quotes, dots after names, square or curly brackets, `#`,
  `;`, newlines) and huge exponents before SymPy sees the text. Even so, do not feed
  it equations from people you do not trust, e.g. in a web service.

## How well it works

From `TESTPLAN.md`, stage A run 6, on the 1.1 code (with the smoothing spline as it was
before 1.4.0; see "Limits in this version"). The test used 14 problems
written before any run, scored against the exact solution on a dense grid:
- stiff, nonlinear, forced and unevenly spaced problems, four of them PDEs;
- 10 to 500 points, noise 0.1% to 20% of the signal's standard deviation;
- constants from 4e-4 to 1.2e5;
- two problems built to be nonidentifiable.

Each ran on 3 fresh seeds and both splits, with default settings: 84 runs. The
data are made by the same equation that is fitted. The problems themselves are
not new to the code: fixes after runs 1 to 4 were diagnosed on them (with other
seeds).

Bars for these numbers were written before the first run and never moved. Run 6
missed three: the one on picks, coverage on one problem family, and one
nonidentifiable run where only one of its two constants was flagged. All three were
accepted in writing.
TESTPLAN.md has all six runs, with the misses of each. The 1.1 tie rule changed no
run: on the same fits, 1.0.0's rule gives the same ties and the same picks.

- When the equation is exact, a model that uses it was truly best in 83 of 84 runs.
  In the other, a Gompertz forecast, the data-only network was.
- The default pick was within 1.5x of the truly best model in 73 of 84 runs (87%;
  the bar was 90%). 6 picks were more than 3x worse; the bar allowed none.
- Three of those 6 came with the table's warning that the ranking rests on fewer
  than 5 held-out points: the two smallest problems, with 10 and 20 points. Two
  (11.7x and 4.8x, quadratic decay forecasts) returned the classical fit, tied with
  a physics polynomial that was better still. In the third (5.4x, 2 held-out
  points) the classical fit was truly best and scored at about the noise, and a
  physics polynomial was returned. The noise-floor tie described under "Ties"
  would have returned the classical fit had its noise level not come out too low.
- On the 72 runs with 5 or more held-out points, 64 picks (89%) were within 1.5x.
  The three over 3x (3.8x, 3.8x, 3.3x) were each returned by the tie order from a
  tie that included the truly best model. On a Gompertz forecast the classical fit
  was returned over the data-only network. On the nonidentifiable second-order
  problem and on Fisher-KPP a physics polynomial was returned over a PINN.
- On the 12 identifiable problems, the classical constants were within 3 standard
  errors of the truth in 72 of 72 fits.
- Over 20 seeds for each of four problem families, each constant's truth fell
  within 1.96 standard errors in 85% to 100% of cases (the bar was 85% to 98%).
  Burgers, at 20 of 20, was over the bar, as in three earlier seed sets.
- One of those 80 coverage fits (advection-diffusion) was stuck in a wrong valley:
  D came out at about zero against a true 0.02, with a training error 24 times that
  of a good fit, and it was returned as ok. Its "not pinned down" line said "D:
  consistent with 0". See "Limits in this version".
- "not pinned down" fired on none of the identifiable runs, and on every
  constant in 11 of the 12 runs of the two nonidentifiable problems. In the other,
  one constant of two was flagged, and a "models disagree" line covered the second.
- The PINN failed on 5 of 6 Gompertz runs (`log(K/u)` once training takes u through
  zero). The table says so, and the other models still ran.

`bench/headroom.py` and `bench/FINDINGS.md` are the smaller development benchmark
the defaults were tuned on.

## Real data

`bench/realG/` holds five reference datasets from the US National Institute of
Standards and Technology (NIST): real measurements with certified constants. The
expected outcome of each was written down before running (TESTPLAN.md, stage G).
- Each set was fitted with NIST's model written as an ODE (10 runs). For Misra1a
  and BoxBOD this also frees the start value, which NIST fixes at zero.
- Every constant the data could not determine was flagged: Eckerle4's two, and
  BoxBOD's k and L. With 5 training points and the start value freed, BoxBOD's L is
  not pinned down to within half its value. NIST's fit of all 6 points, with the
  start fixed, gives it 6%. Every unflagged constant was within 3 standard errors of NIST's
  certified value, except Misra1a on the random split (A and k at 3.1 and 3.3
  standard errors).
- 2 of the 9 outcomes written down in advance were not met (3 in the first run,
  before the profile check flagged BoxBOD's L on the forecast as expected);
  TESTPLAN.md explains each.
- These sets have 6 to 35 points, so 1 to 7 are held out. A data-only model was
  picked in 6 of the 10 runs, so on data this small the ranking is a rough guide.
- Rerun on the 1.1 code, every run gave the same picks, ties, notes and held-out
  errors. Not rerun since the 1.4.0 spline change.

`bench/realG/` also holds one PDE test on real data: a week of hourly soil
temperature at 5, 10, 20, 50 and 100 cm from NOAA's US Climate Reference Network
(station Lincoln 11 SW, Nebraska, April 2025; `bench/realG/soil_lincoln_2025.csv`),
fitted with the heat equation `u_t = a*u_xx`, with the top and bottom sensors as the
edges. Six outcomes were written in TESTPLAN.md before the run. Apart from the range
for a, committed earlier, they were committed only with the results, so the record
cannot prove the order. Two were missed, both on the random split. The classical fit
gave a = 0.0096 +- 0.0003 m^2/day, below the 0.02 to 0.09 written in advance (a
range from general knowledge of soils, not a cited source). Its held-out error (0.23
degrees C) was 4.7 times the smoothing spline's (0.05).

After the run, the data turned out not to follow one value of a. Read off how the
daily swing shrinks and lags between two depths (`bench/realG/soil_harmonics.py`; a
rough method that assumes a uniform layer and a steady daily cycle), a is about
0.01 m^2/day between 5 and 10 cm and 0.18 to 0.33 between any two depths from 10 cm
down. The classical fit matched the top pair, where the daily swing is largest.
These data cannot say why the top differs. A misplaced sensor would have to be
about 20 cm off to explain it. A different top layer, heat carried by water, or
weather that is not a steady daily cycle could each contribute; none was tested. The `+-` (3.5%) did not show the trouble. Three other things in
the output did: the classical fit ranked fourth, outside the noise; the three
models that use the equation gave a from 0.0006 to 0.0096 on the same split; and the forecast split
gave a = 0.0117 +- 0.0004, 4.1 combined standard errors from the random split's.

On the forecast split (the last 1.4 days held out) the outcomes written in advance
were met, including the trouble: the classical fit was best (1.8 degrees C held-out
error, against 3.0 for the PINN), but its error at 5 cm was 3.5 degrees because it
held the top edge at its last training value, and it printed no note saying so. The
note was added after the run (see "Limits in this version").

`bench/real/` holds six measured time series from the data sets of Lomen and
Lovelock's ODE textbook. They were run on an earlier version of equationnet;
`bench/real/FINDINGS_REAL.md` has the results, which predate the current tie rule
and fits. One lesson from them still holds: error bars assume the equation is
exact. There, the fitted room temperature for coffee cooling came out well above
the stated one. A likely reason is that Newton's law of cooling is only
approximately right for a cup of coffee, which no error bar computed from noise
can see.

## Status

1.4.1: a fix for systems. When the solver failed before reaching any of the times asked
for (for example a predict_at time, or a held-out point before the first training time),
1.4.0 hit a TypeError. Depending on where, the fit stopped with that error, the classical
fit was reported as failed with it, or the "which equation" check was reported as not run.
1.4.1 gives no prediction (NaN) at those times instead. The bug is in equationnet and can
happen with any SciPy version; it showed up when the GitHub tests failed on Python 3.10
(SciPy 1.15.3). Nothing else changed: a run that 1.4.0 finished without this TypeError
gives the same results.

1.4.0: systems of equations, and a fix to the smoothing spline.
- Systems of two to four ODEs, one per measured quantity: `en.fit([...], data)` or several
  quoted equations on the command line, `noise=` (`--noise`) for known noise levels, the
  checks and validation described in "Systems of equations", and an example,
  `en.example_data("predator_prey")`. Single-equation results do not change, except
  through the spline.
- The data-only smoothing spline picks its smoothness by cross-validation over a range of
  values. Up to 1.3.1 it came out far too smooth on wavy data. Its scores change, and with
  them can the ties, the returned model and the "equation may be incomplete" line.
- Its recheck (`research/spline-fix/`, bars written before the fix was coded) passed every
  bar but two. One is minor: a line of the spring example's output (`returned:`, below)
  changed beyond what the examples bar allowed. Right single equations warned in 0 of 72 fresh fits, wrong ones in 30 of
  30 at 150 points, and the classical fit was lowest or tied on every right equation, as
  with the old spline. On wrong single equations the classical fit was beaten by more
  than the noise in 27 of 60 fits, against 36 of 60 in the 1.2.0 record. **The failed bar:**
  false alarms on right systems, 3 of 36 against at most 2. Rerun with the old spline, the
  same three alarms fire, so they are limits of the systems path (see "Limits in this
  version"). The maintainer shipped the fix over both failed bars.
- On the spring example the classical fit is still tied with the polynomial and the
  spline, but it is now the lowest of them, where before the spline was. The spline is
  worse on a few dozen points and on forecasts: see "Limits in this version".
1.3.1: easier to use with your own data. No score, fit, warning or check changed.
- Columns the equation does not use, including text columns, are left out with a note
  instead of stopping the fit. If leaving one out would repeat a point, it still stops.
- With one variable and no column of its name, the only column that always increases (or,
  of several, the one named like a time) is read as that variable, with a note.
- The summary shows a learned unknown function (`learned:`, `result.learned()`,
  `--learned FILE`).
- `predict_at` accepts your own column names, as `columns=` does.
- Command line: options may come before the equation and the data; `--predict-at` takes
  values such as `7` or `7,8,9`; `--out` naming a file stops before the fit.
1.3.0: three changes to what equationnet tells you, and ease of use.
- The leftover-shape check (see above): `Result.shape`, `Result.shape_notes()`, a
  `leftover shape:` line in the table, and its warning in `Result.equation_notes()`.
- Yardsticks: where the classical fit applies, the PINN and the physics polynomial are
  scored and shown (marked `y`) but never returned, so `result.best` can differ from 1.2
  on the same data. PDEs and equations with an unknown function are unchanged.
- `rules=` for signs and ranges of constants, built into the classical fit.
- Ease of use (four simulated first-time-user reviews by AI agents): a verdict above the table
  (`Result.summary()`, also what `print(result)` and the command line show),
  `Result.constants`, `Result.checks()`, `Result.residuals()` (`--residuals FILE`),
  `columns=` (`--columns`), the measured column found from the equation, units in
  headers, `du/dt`, `e^x` and `Exp(x)` read and said, notes for `ku` and `k(u - a)`,
  `predict` on a pandas Series of values, NaN in and NaN out for any input, a warning when a data-only
  model predicts outside the data, plain messages for spreadsheets, files with no header,
  bare arrays and mixed-up command lines.
- Two number fixes: standard errors no longer break when constants differ in size by many
  orders of magnitude, and the ODE fit's solver tolerance scales with the data (data of
  size 1e-9 fitted worse and raised false warnings).
The table keeps its columns; it gains the `y` marker and the `leftover shape:` line.
`print(result)`, the notebook view and the command line now show the verdict above the
table (in 1.1.2 to 1.2.1 they showed the table alone); `result.table()` is unchanged.
1.2.1: documentation only: the limit above (the "equation may be incomplete" line is a
size check, not a significance test).
1.2.0: an "equation may be incomplete" line when the classical fit is beaten on
held-out points by more than the noise and by at least 1.5x (see above), and
`Result.equation_notes()`. No score, tie, pick or constant changes.
1.1.2: usability fixes, no change to any result: `en.example_data()`, `predict` takes a
flat list or a number when there is one variable and matches named input (a DataFrame
or dict) by column name, a result displays as its table, a
note when a data column is never differentiated, `equationnet --version`. 1.1.1 added
the citation files. New in 1.1.0: the tie rule caps the noise level for built-in models
whichever model is lowest. Data-only models that all fit badly no longer make
models many times worse than the lowest tie with it, except on few held-out points
(up to about 4 times on 5, 4.8 times on 4 and 12 times on 2; see "Ties"). In `TESTPLAN.md` stage A run 6 the cap
changed none of the 84 runs scored against the bars. It took effect only in a
separate report-only sweep on one equation family. The models themselves are
unchanged. 1.0.0 added your own model in the comparison
("Your own model", tested in stage J). The arguments of `fit()` and the layout of
the table are kept stable within 1.x.

## License

The code and documentation are under the MIT license (`LICENSE`). The data tables
in `bench/real/datasets.py` and `bench/realG/datasets_g.py` are third-party
measurements, not covered by that license. They are reproduced as published, with
credit to the sources named in each file; neither source page states license
terms. If you hold rights in any of them and object, open an issue and they will
be removed.

`bench/realG/soil_lincoln_2025.csv` is derived from NOAA's US Climate Reference
Network hourly data (NOAA National Centers for Environmental Information), a US
government work in the public domain; `bench/realG/soil.py` rebuilds it from the
published file.
