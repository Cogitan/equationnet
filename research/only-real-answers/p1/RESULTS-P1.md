# P1 results: the PINN and physics polynomial become yardsticks

*2026-12-13. Bars: PREREG-P1.md (frozen round, then amendment A1, each committed before its
seeds ran). Grades: grade_p1.txt, grade_a1.txt. Exploratory step between them:
explore_yard.txt.*

## In one paragraph

The PINN's and physics polynomial's curves do not solve the typed equation (it is only a
training penalty for them), yet today one of them is returned in 7 to 14 of every 66
simulated datasets (41 of the 42 across four runs on wrong equations), with the equation's constants read off a
curve that is not a solution. Handing their constants to the exact solver never found a
better real answer than the classical fit (0 of 132), so walling them adds nothing, and
dropping them was chosen. But dropping lost real evidence: at 50 points, 4 wrong equations
were caught only because a loose curve beat the exact solution. The version that ships keeps
them as **yardsticks**: shown, never returned, constants hidden, still counted in the
"equation may be incomplete" check. On fresh seeds it passed every bar: never returns a
loose curve, same warnings as today, the classical fit returned on every right equation.

## Frozen round (seeds 5001-5003, 132 datasets; real data 16 runs)

| | 150 points / 1% | 50 points / 5% |
|---|---|---|
| loose curve returned today | 10 of 66 | 14 of 66 |
| exact solution / own curve, held-out error (median, PINN; poly) | 1.14; 1.13 | 1.08; 1.27 |
| same, wrong equations only | 1.34; 1.40 | 1.24; 1.41 |

- **D-a**: a loose model's exact solution trained below 0.98x the classical fit in **0 of
  132**. **D-b**: no constant warning on the real data depends on the loose models (coffee
  A, RLC c and k, pendulum c and k are flagged by all three versions). So **DROP**.
- DROP at 150/1%: S1, S2, S3 pass. At 50/5%: **S1 fails** as written (one incomplete note
  on a right equation, T1 forecast 5001, the same one today gives), **S2 fails** (11 caught
  against today's 15). DROP did not ship.
- All 4 lost catches had a loose curve as the only model beating the exact solution by
  more than the noise (three T4, two of them forecasts, where the data-only models cannot
  compete).

## Amendment A1: yardsticks (seeds 6001-6003, built into fit.py)

| bar | 150 points / 1% | 50 points / 5% |
|---|---|---|
| A1-S1 right equations: classical returned (today) | 36/36 (36) | 36/36 (35) |
| A1-S1 incomplete note on right equations (today) | 0 (0) | 0 (0) |
| A1-S2 incomplete note on wrong equations (today) | 18/30 (18) | 8/30 (8) |
| A1-S3 yardstick returned (today: loose curve returned) | 0 (11) | 0 (7) |
| picks changed where today was not a loose curve | 0 | 0 |

- **A1-S4** real data: constant warnings equal today's in 16/16. One pick changes:
  theophylline forecast, PINN to the classical fit.
- **A1-S5** test suite: the first run failed one test, a round-1 rules test that expected
  the "rules do not limit the PINN" note on an equation where the PINN is now a yardstick
  (intended). The test now checks both sides (note with an unknown function, none without).
  Rerun of the whole suite: **312 passed, 2 skipped** (pandas not installed), 531 s
  (pytest_a1_rerun.log). A1-S5 PASS after the test update.
- Where today returned a loose curve, the yardstick version returns the classical fit or
  the data-only polynomial; the returned model's held-out error is a median 1.10 times
  today's at 150/1% (max 1.73) and 1.36 times at 50/5% (max 2.38). That is the price of
  returning only real answers; the incomplete note still fires in those cases as before.

## What changed in the product (dev tree, uncommitted)

- `fit.py`: `Candidate.yardstick`; `YARDSTICKS = ("pinn", "poly_physics")`, marked when the
  equation has one variable, no unknown function, and the classical fit applies.
  `Result.answers`; `tied` and `best` are judged among answers; `equation_notes` among all
  ranked models; the table marks yardsticks `y`, hides their constants and explains them;
  the incomplete note says when its evidence is a yardstick; only yardsticks finished ->
  an error in words. The rules note is given only for loose models that are not yardsticks.
- `guide.py`: the plain-words summary does not count a yardstick as "using the equation".
- `tests/test_fit.py`: two yardstick tests; the rules-note test updated.
- `README.md`: the models section, the tie rule, Limits, and the `rules` option.
  The example table is re-recorded (readme_example.txt): same held-out errors as before;
  the PINN and physics polynomial now show as yardsticks, and 3 models tie instead of 5.

## Not done

- PDEs and unknown functions: loose models can still be returned there (README says so).
- P1's "solver error as a band": the classical ODE fit's solver error is not yet stated.
