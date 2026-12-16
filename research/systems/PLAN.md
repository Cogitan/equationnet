# Systems of equations in equationnet: plan and bars (2026-12-14)

Asked for by the maintainer on 2026-12-14, after a plain explanation of what fitting a
system of equations would mean. (This paragraph was reworded on 2026-12-16, after the
bars were frozen, to replace a quoted chat message. No bar, rule or number changed.)

Status: nothing built, nothing fitted. A first draft was reviewed adversarially by a fresh
agent (REVIEW-2026-12-14.md: 7 blockers, 9 should-fix, 5 minor; its check scripts are in
review-scripts/). This version answers every item; the map is at the end. The bars below
are frozen by the commit that adds this file and make_data.py, before any validation
seed is run. Changing a bar after that needs a dated amendment written before the next
run, as with P1's amendment A1.

## The question

Can equationnet take two or more coupled equations, one per measured quantity, and give the
same kind of answer it gives for one equation: the constants with honest error bars,
whether the equations forecast better than no equations, a warning when the system looks
incomplete, and which equation the problem is in?

    en.fit(["R' = a*R - b*R*F", "F' = c*R*F - d*F"], "counts.csv")

## Scope of the first version

In:
- Ordinary differential equations in one variable (`t`), two to four equations.
- One equation per measured quantity, all measured at the same, evenly spaced times. A row
  with any target missing is dropped and the table names the rows.
- Target rule (review item 15): an equation's target is the quantity whose highest
  derivative it is solved for. Another target may appear in it only below its own
  equation's order (as part of the state); otherwise the fit stops with a message.
- Any order per target. Constants shared between equations are one constant.
- `known=`, `rules=`, `columns=`, `predict_at=`, `split=`, `holdout=`, `cv=`, `seed=`, and a
  new `noise={"R": 30, "F": 2}`.

Out, said in words when hit:
- A quantity in the equations with no data column (the hidden-quantity case). Phase 2.
- PDEs, unknown functions `f(...)`, uneven time grids, and measured driving inputs typed by
  the user. (The localization check below uses measured inputs internally; offering them to
  users is a separate change.)
- The PINN and the physics polynomial: "does not apply to systems in this version".
- Models of your own (`custom(...)`): stop with a message for systems.

Single equations keep exactly today's behavior and output (B8).

## Prior art (narrowed after review item 14)

Search on 2026-12-14 (standard web search: pyPESTO, AMICI, PEtab and PEtab Select, COPASI,
Data2Dynamics, PyGOM; "compare mechanistic ODE model against data-driven baseline held-out
error"), plus what is well known. Fitting ODE systems is mature in those tools: multistart
fitting, profile likelihoods, identifiability, and goodness of fit per measured quantity.
PEtab Select chooses among mechanistic models by AIC, BIC and similar. Comparing
mechanistic forecasts with statistical baselines on held-out data is routine in studies
(epidemic forecast hubs, the universal differential equation and SINDy literature), done
by hand. We did not find a fitting tool that, as a built-in step, scores a typed ODE system
against models with no equation on held-out points and states the result in words.

So equationnet does not need to beat those tools at fitting. It must reach the same best
fit (B3) and add the comparison and the checks. The README sends large or stiff systems to
those tools.

## Design

### Noise levels and combining quantities (items 7, 10, 11)

Each target gets a noise level: the user's (`noise=`), or the fourth-order difference
estimate from round 1 (research/only-real-answers/round1/noise.py, moved into the package).
It is computed per target on all rows before the split (it uses no model and no held-out
error; it does see the held-out values, which only set a scale), and only on an even grid.
"At least 50 points" counts all rows. Below 50 rows without `noise=`, the column's spread
is used and the table says the weighting is rough. Every validation record stores
estimated over true noise per target.

The classical fit divides each target's residuals by its noise level and fits the stacked
vector. After the fit, each target's variance is re-estimated from its own residuals
(degrees of freedom split by rows) and the fit is redone once with those weights; the
standard errors then use per-target variances, not one pooled one (item 11).

Scoring: held-out residuals in noise units, stacked, give the combined held-out error. The
table also shows each target's own held-out error. The existing tie rule and noise floor
run on the stacked residuals (their per-target pieces, such as turns() and train_rmse,
are summed or stacked; item 21).

### The classical system fit (item 13)

- State: every target and its derivatives below its order.
- Starts: (a) a gradient-matching start: smoothed curves and their derivatives, constants
  fitted to the right-hand sides (linear least squares where the equations are linear in
  the constants, nonlinear otherwise); (b) the existing start read off the data and the
  random screen, with each random constant's sign taken from the gradient-matching start;
  (c) start values per target from the same option index across targets (7 options, not
  7^m), then fitted jointly with the constants in the full fit.
- A smoothed start value of a target that is negative while all its data are positive is
  checked in development on S2 at 50 points and 5% (its I starts at 5 against noise of
  about 24); the fix, if one is needed, is chosen on development seeds.
- Tie rule: turns() sums the turning points over all targets.

### Checks

- System-level incomplete line: the classical fit's combined held-out error is at least
  1.5 times the lowest (the existing rule on the combined score).
- Leftover-shape check per target, alpha 0.01/m (Bonferroni). It flags the system, not an
  equation: in a coupled system a wrong term bends every curve (review item 3: every target
  of every W case misses by more than the 1.5x margin).
- Localization check (item 3, option b): each equation is fitted alone, its other targets
  entering as measured inputs (a smoothing spline through their training data). An
  equation whose solo fit leaves a shaped residual (the existing shape check, alpha 0.01/m)
  is named. Only this check names an equation.
- Constants INCOMPLETE_RATIO 1.5, SHAPE_ALPHA 0.01 (before the /m split), TIE_SE 2.0 and
  NOISE_QUANTILE 0.975 keep their single-equation values and are not tuned on systems
  (item 6c). The 1.5x line is a margin, not a test, so it is not split over targets
  (item 17).

## Test cases (fixed in make_data.py)

make_data.py holds every truth, start value, time range, the grid (even), the solver
(LSODA, rtol 1e-10, atol 1e-12) and the noise rule (sigma = pct times the range of the
noiseless column). Truths are jittered per seed: every fitted constant and nonzero start
value times exp(U(-0.2, 0.2)), from `default_rng([seed, 2])`; noise from
`default_rng([seed, 1])`; `en.fit` gets the plain seed (items 6b, 16).

Right systems:

| id | typed | measured | nominal truth |
|---|---|---|---|
| S1 | R' = a*R - b*R*F; F' = c*R*F - d*F | R, F | a 1, b 0.1, c 0.075, d 1.5; R 10, F 5; t 0..15 |
| S2 | S' = -beta*S*I/N; I' = beta*S*I/N - gamma*I; Rc' = gamma*I (N 1000 known) | S, I, Rc | beta 0.5, gamma 0.1; S 995, I 5, Rc 0; t 0..60 |
| S3 | x1'' + c*x1' + k*x1 + g*(x1 - x2) = 0; same for x2 with (x2 - x1) | x1, x2 | c 0.1, k 1, g 0.2; x1 1, x2 0, at rest; t 0..40 |
| S4 | A' = -k1*A; B' = k1*A - k2*B | A, B | k1 0.5, k2 0.15; A 10, B 0; t 0..30 |
| S5 | v' = v - v^3/3 - w + Iext; w' = e*(v + a - b*w) | v, w | Iext 0.5, e 0.08, a 0.7, b 0.8; v -1, w 1; t 0..100 |
| S6 (held out) | x' = a*x + b*y; y' = c*x + d*y + e*z; z' = f*y + g*z | x, y, z | a -0.4, b 0.3, c 0.2, d -0.5, e 0.25, f 0.3, g -0.2; x 5, y 0, z 1; t 0..20 |

S6 is the held-out right system (item 6a): three equations, seven constants, three of them
negative though written with `+`, so the search must find the signs (item 13d).

Incomplete systems (data from a richer truth; the typed system is the S case unless shown):

| id | data from | typed | equation to name |
|---|---|---|---|
| W1 | S1 with prey crowding: R' = a*R*(1 - R/K) - b*R*F, K 30 | S1 | R |
| W2 | SEIR: S' = -beta*S*I/N, E' = beta*S*I/N - sigma*E, I' = sigma*E - gamma*I, Rc' = gamma*I; sigma 0.3; E 0 at the start, not measured | S2 | I |
| W3 | S3 with a hardening spring in x1: + h*x1^3 on the left side, h 0.5 | S3 | x1 |
| W4 | A' = -V*A/(Km + A), B' = V*A/(Km + A) - k2*B; V 1, Km 2, k2 0.15 | S4 | A or B |
| W5 | S5's truth | v' = q*v - w + Iext; w' as S5 | v |
| W6 (held out) | S6 with z' = f*y + g*z - h*z^2, h 0.3 | S6 | z |

Before validation, S6 and W6 may only be simulated noiseless (`make_data.py --ranges`, done
2026-12-14: S6 x 1.0..5, y 0..1.38, z 0.94..1.99; W6 z 0.40..1.0); no fit runs on them.

Conditions: 150 points at 1% and 50 points at 5%, on the default random split; the forecast
split for B6; condition U (item 10): S1 at 150 points with R at 1% and F at 5% of range.

Seeds (none in the repo as of cd15453): development 9101-9103 (S1-S5, W1-W5 only);
validation 9201-9203; coverage 9300-9319 (all six right systems, 150 points, 1%, classical
fit only); condition U 9320-9339.

## Bars (frozen at the commit)

- **B1 finishes**: a fit finishes when it raises nothing and returns finite constants
  (finite standard errors not required; reported). On the validation runs: at least 35 of
  the 36 right-system runs (6 systems x 2 conditions x 3 seeds). On the coverage fits, per
  system: at least 19 of 20 (item 8).
- **B2 error bars**, per right system on its 20 coverage fits, over all its fitted
  constants (item 1). Fail if misses of +-1.96 standard errors exceed the binomial 99th
  percentile at 5%: more than 6 of 40 (S2, S4), 7 of 60 (S3), 9 of 80 (S1, S5), 14 of 140
  (S6). Coverage above 98% is reported with the RMS of z = (fit - truth) / SE, and fails
  only if that RMS is below 0.7 (bars clearly too wide). The same bar on condition U (80
  intervals, more than 9 misses fails).
- **B3 finds the best fit** (item 4). With cost = 0.5 * sum of squared scaled residuals on
  the training points, the oracle = the same fit started at the true constants and true
  start values (every state), same points and weights, and s2 = 2 * cost_oracle /
  (training residuals - fitted numbers): pass a run if 2 * (cost_lowest - cost_oracle) /
  s2 <= 3.84, where cost_lowest is the lowest cost the search found, before the tie rule.
  Also recorded: the cost at the true constants without fitting (the best fit can never be
  above it, so cost_lowest <= cost_at_truth + 0.5 * s2 is a second valley check), and
  whether the returned fit differs from the lowest. Bar: at least 35 of 36 validation runs,
  and at least 19 of 20 coverage fits per system and on condition U.
- **B4 no false alarms**: on the 36 right-system validation runs, the system-level line,
  the shape check and the localization check together warn in at most 2 runs (passes about 97%
  of the time at a 2% per-run false-alarm rate).
- **B5 catches**: on the 18 incomplete runs at 150 points and 1% (6 cases x 3 seeds), at
  least 16 warn at system level (item 9: the typed systems miss by 3.75 to 17 noise units
  there, so a working check catches nearly all). Reported, not barred: the rate at 50
  points and 5%, where the misfits are 0.4 to 3.5 noise units (review item 9).
- **B6 names the equation** (item 3): on the same 18 runs, the localization check names the
  listed equation and no other in at least 15 (W4 counts if it names A, B or both).
- **B7 the equations help** (item 2), forecast split, 150 points, 1%, all models including
  the neural network (decided now: it is never dropped from these runs). On the 18
  right-system runs, both: the classical fit's combined forecast error is at most 1.5
  noise units in at least 15, and below the best data-only model's in at least 15. The
  same runs on W1-W6 are a control, reported next to B7: if the wrong systems also pass,
  the README says so. (S5's forecast window, t 80 to 100, holds no upstroke, and S2's is
  the slow tail; noted so the reader knows what the forecast tests.)
- **B8 single equations unchanged**: the full test suite passes, and
  examples/coffee_output.txt and spring_output.txt reproduce except times and the neural
  network's last digits.
- **B9 time**, reported: median wall time of a default system fit per system.

## Kill and fork rules (frozen at the commit)

- **K0** (prototype, before any package change): the joint classical fit and the oracle,
  written outside the package, on development seeds at 150 points and 1%. If B3's rule
  fails on more than one of S1-S5, stop and report; nothing goes into the package.
- **K1**: B1 or B3 fails: do not ship.
- **K2**: B4 fails: the checks do not run on systems and the verdict says so in words.
  Ship only with Dylan's yes.
- **K3**: B5 fails: the system-level warning ships as "not validated" in words, only with
  Dylan's yes. B6 fails: the table shows held-out error per quantity and names no
  equation.
- **K4**: B2 fails on one system: ship with that system's miss in the README, as stage A
  did. On two or more: no `+-` for systems; constants shown with the reason in words.
- **K5**: B7 fails: report to Dylan before anything ships.

## Stages and size

0. Commit this file and make_data.py (bars frozen), so nothing seen in the prototype can
   move a bar.
1. Prototype and K0 (research/systems/proto/), development seeds only. Also the
   development look at S5's v noise estimate at 50 points (item 7: median 1.55x high in
   the review). The estimator stays; the weighting error is part of what B2 and B3 test,
   and the ratio is recorded per run.
2. Build into the package on development seeds; tests; single-equation output unchanged.
3. Validation, in the background, alone (never beside agents or the test suite):
   108 default fits (36 right and 36 incomplete on the random split, 18 right and 18
   incomplete on the forecast split), 140 classical-only coverage fits, 176 oracle fits.
   Roughly four hours on this machine, run in two blocks. If development timing points
   above six hours, ask Dylan about a short rental first (nothing is dropped from the
   runs to save time).
4. Grade, write RESULTS.md, report to Dylan.
5. If it ships: README section and limits, TESTPLAN section, writing preflight, 1.4.0.

## Not in this round

- Hidden quantities (phase 2): constants are often not pinned down when a quantity is not
  measured; saying so needs the identifiability work (Q4 in
  research/only-real-answers/DIRECTION.md) first.
- Profile ranges instead of `+-` (Q3 there).
- Real data, after the simulated bars pass, open data only (the Hudson's Bay lynx and hare
  pelt counts are the classic two-quantity set).

## Review items and where they went

1 B2 rewritten (binomial lower bar, RMS z upper). 2 B7 absolute part, W control, network
always runs. 3 localization check and B6. 4 B3 formula, lowest before the tie rule, true
start values, cost at truth. 5 make_data.py complete (W4's B, all starts, even grid,
W3's side, W5's typed form, solver). 6 S6 and W6 held out, jittered truths, check constants
not tuned. 7 noise on all rows before the split, even grid, 50 = rows, ratio recorded, S5
dev look. 8 B1 and B3 also on coverage fits. 9 B5 at 16 of 18, 50-point misfits stated.
10 condition U. 11 per-target variances and one reweighted refit. 12 K1, K3. 13 starts,
signs, turns(), S2 negative start. 14 prior art narrowed, searches named. 15 target rule.
16 seed streams. 17 B4 odds and why the 1.5x line is not split. 18 Bonferroni kept.
19 run count redone. 20 Iext renamed; "finishes" defined. 21 noise estimator moved into the
package; per-target pieces of the tie rule stated; forecast windows noted.

## Amendment A1 (2026-12-14, before any validation seed was run)

Stage 1 (proto/RESULTS-K0.md) found that make_data.py drew every case's noise and truth
jitter from the same two streams (`[seed, 1]` and `[seed, 2]`), so with one seed the first
column of every system got the same standard-normal draws. The streams are now
`[seed, 1, k]` and `[seed, 2, k]`, k = the case's position in CASES. No bar, case, seed
or condition changes. K0 was graded on the old streams (development seeds only); it is not
rerun. Dylan: "Yes, go ahead".

## Amendment A2 (2026-12-14, stage 2, before any validation seed was run)

Found while building on development seeds (S1, seed 9102, 150 points, 1%):

1. The fits' finite-difference slopes used SciPy's default step, which sits below the
   solver's own error (rtol 1e-8), so some fits stopped early. Fitted alone, one equation
   ended at a cost of 273 against 85 at the true constants. Every fit now uses a relative
   step of 1e-4, the single-equation fit's own DIFF_STEP. This is a search fix; no bar
   changes.
2. The localization check runs only when a system-level check (the 1.5x line or a
   per-target shape check) warns. Fitted alone with the other quantity as a smoothing
   spline through its training data, a right equation can leave shaped leftover error:
   the spline's errors pile up in the solved curve (S1 seed 9102, R: residual ratio 1.57,
   p 0.001 on training-row splines; p 0.047 with splines through all rows; noise-like with
   the true curves as inputs). Run alone, the check would raise alarms on right systems.
   Gated, it can never raise one on its own; its job is to place a warning the system
   checks already gave. B4 still counts all three checks; with the gate, only the first
   two can fire on a right system. B6 is unchanged: on the 18 incomplete runs it still
   needs the listed equation and no other named in at least 15.

## Amendment A3 (2026-12-15, after the validation run; a fix and its own recheck)

The validation run (RESULTS.md, problem 1) found that one failed solve blanked every
prediction. On S5, seed 9202, 50 points, 5%, the held-out times included t=0 while the
first training time was 2.04. Solving FitzHugh-Nagumo back to t=0 blows up, `simulate`
returned nothing, and every held-out point, forward ones included, came out NaN. The fit
was marked failed with its constants right (Iext 0.580 against 0.586).

1. `predict` now gives NaN only at the times the solver did not reach; a failed backward
   solve leaves the forward times alone. The fit itself is unchanged.
2. A held-out point before a fold's first training time that the equations cannot be
   solved back to is left out of EVERY model's score (data-only models included), so all
   models are still scored on the same points. The result says how many and at which
   times. The leftover-shape and localization checks drop the same rows. Forward points
   the equations fail on still make the fit fail, as before.

Tried and dropped first: fitting the state at the earliest data time with the constants
held. On this run it tied with the fit at v(0) = -38 (truth -0.87): the equations pull
every start onto the same curve within about 2 time units, so the training data cannot
say where the curve started. A number there would be a confident wrong answer.

Because this fix was made after seeing validation results, it is rechecked on seeds no
earlier stage has used (recheck.py, results in recheck/):

- Fresh set: for each right system S1-S6 and each of 150 points/1% and 50 points/5%,
  the first 3 seeds from 9400 upward whose random split holds out the first row (chosen
  from the split alone, before any fit). 36 runs, default models.
- R1: the equation fit finishes in at least 35 of 36.
- R2: a false alarm (any check warns) on at most 2 of 36.
- R3: the search finds the best fit (B3's test) in at least 35 of 36; an unfinished fit
  counts as a miss.
- R4: no change elsewhere: the 6 block A runs at seed 9201, 150 points, 1% (S1-S6), rerun
  with poly, spline and equation_fit, match their stored held-out scores and constants to
  a relative 1e-9.
- The recheck reports how many of the 36 runs had a point left out. If none did, the new
  path is covered only by S5 seed 9202 and the tests, and RESULTS.md says so.

If R1-R4 pass, stage 5 starts. If one fails, the fix is not shipped as is; the failure
goes to Dylan.
