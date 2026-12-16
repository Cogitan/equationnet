# The spline fix's recheck: results (2026-12-15)

Bars: PLAN.md in this folder, written before the fix was coded and before any run (its
SHA-256 and time are in PLAN.sha256). Runs: `python run.py single`, `python run.py systems`,
`python run.py grade` (grades.txt). Records: single.jsonl (132 fits), systems.jsonl (108
runs), p1.jsonl.

Two systems runs first ended in a MemoryError (the machine ran short of memory; no fit
result): A/W6/9502/50/0.05/random and B/S1/9501/150/0.01/forecast. Their records are kept in
systems_memerr_removed.jsonl; both were rerun and finished. No other run failed.

## Bars

| bar | result | needed | |
|---|---|---|---|
| P1 spline alone, random split | 8 of 204 pairs more than 1.2x worse; median new/old 0.995 | at most 10.2; at most 1.0 | PASS |
| P2 unit-free | test passes (1e-6 and 1e6) | | PASS |
| P3 single equations, warning | right 0 of 72; wrong at 150 points 30 of 30 | at most 2; at least 12 | PASS |
| P5 systems, no false alarms | 3 of 36 right runs | at most 2 | **FAIL** |
| P6 systems, catches | 18 of 18 wrong runs at 150 points | at least 16 | PASS |
| P7 systems, equations help (forecast) | at most 1.5 noise units 18 of 18; below the best data-only model 18 of 18 | at least 15 each | PASS |
| P8 test suite and examples | suite passes; examples change in the allowed lines plus one more | | **not met as written** (see below) |

Reported, no bar:
- P1: the new spline is more than 2x better in 44 pairs, all on systems data (single
  equations: median 1.002, none more than 2x better). Worst new/old 1.66. Forecast split: median
  new/old 1.52, as expected (an over-smooth spline extrapolates more gently).
- P3: wrong equations at 50 points warn in 24 of 30. The 1.2.0 fresh run gave 19 of 30 and 6
  of 30, but 1.3.0 added the leftover-shape check to the same warning, so the rise is not the
  spline's.
- P4 (the classical fit on single equations):

| | right: lowest | tied | beaten | wrong: lowest | tied | beaten | spline lowest (right / wrong) |
|---|---|---|---|---|---|---|---|
| new spline, seeds 3101-3103 | 40 | 32 | 0 | 3 | 30 | 27 | 1 / 11 |
| old spline, 1.2.0 fresh, seeds 3001-3003 | 41 | 31 | 0 | 4 | 20 | 36 | 2 / 8 |

- P6 at 50 points and 5%: 12 of 18. P7 control: wrong systems are at most 1.5 noise units in 0
  of 18 and below the best data-only model in 9 of 18 (the validation run gave 7 of 18).
- The spline was the returned model in 10 of 108 system runs.

## P5: the three alarms are not the spline's

Rerun with the 1.3.1 spline (old_spline_alarms.py, old_spline_alarms.jsonl), every check gives
the same verdict in all three runs, and the classical fit's score is identical:

- **S1, seed 9502, 50 points, 5%**: the classical search missed the best fit (B3's test:
  statistic 2606 against 3.84; a is 17 standard errors off, b 10). The fit scores 6.9 noise
  units; the shape check warns on R and F and the held-out line warns. The warning is about
  a wrong fit, but on a right system it counts as a false alarm. The first B3 miss in 108
  right-system runs (validation 0 of 36, A3 recheck 0 of 36, here 1 of 36).
- **S6, seeds 9500 and 9502, 150 points, 1%**: the fit is good (B3 passes; every z within
  2.53) and the leftover-shape check warns on one quantity (y, p 0.0006; x, p 0.0019; the line
  is 0.01/3 = 0.0033). S6 at 150 points has now been run 9 times (3 in validation, 3 in the
  A3 recheck, 3 here) with 2 shape alarms; at the check's own rate about 1 in 100 runs would
  warn.

Pooled over the three fresh sets of right-system runs (validation, A3 recheck, this run),
the systems checks raised a false alarm in 3 of 108 runs.

By the plan's rule a failed bar means the fix does not ship as it is and the failure goes to
the maintainer.

## P8: test suite and examples

- Full suite, run alone: 373 passed, 1 failed (suite.log, not committed).
  `test_underfitting_data_only_models_do_not_tie_with_a_much_better_built_in` assumed that
  every data-only model underfits u = 1 + 2t + 0.5 sin(25t). The new spline follows the
  wiggle by nearly interpolating (held-out 0.143 against 0.38 for the others; training error
  1e-8; lam at the grid's bottom, 1e-14), so the premise no longer holds and the noise-floor
  cap the test exists for is out of play. The test now fits without the spline, and it passes.
  After the preflight fixes, the full suite on the final working tree, run alone: 375 passed.
- examples/coffee_output.txt: only the spline's score changes, 0.2505 to 0.2901 (still tied,
  still 4th). Verdict, constants, ties and returned model are unchanged; times and the
  network's last digit vary as before.
- examples/spring_output.txt: the spline goes from 0.05551 (lowest, tied) to 0.08111 (5th,
  tied). The classical fit becomes the lowest of the tied models, so the "tied with" line
  names the polynomial (allowed: it quotes a data-only model) and "returned" now says "the
  lowest held-out error" instead of "tied with the lowest error and the one the equation
  constrains most". That last line is not in P8's list, so P8 is not met as written; the
  change follows from the spline's row moving, and nothing else in the output changed.
  Constants unchanged.
- Environment: the examples were rerun with the project's development environment (torch
  2.15.0+cpu, SciPy 1.18.1), the one the 1.3.1 records came from, where the network's
  errors reproduce (spring 0.2913, coffee 0.2493). The recheck runs above used the system
  Python (torch 2.6.0, SciPy 1.17.1), where the spring network gives 0.2491. The old
  spline's oversmoothing is the same in both SciPy versions (predator-prey R 10.98, spring
  0.05551).

## Found beyond the bars: cross-validation undersmooths on few points

Both recorded examples show the new spline worse than the old, and in both the chosen lam
is smaller than the best one for their held-out points (diagnosis, not a test):

| | training points | lam chosen | held-out at that lam | best lam on the grid (held-out) | old spline |
|---|---|---|---|---|---|
| spring | 32 | 1e-14 | 0.0811 | 1e-5 (0.0645) | 0.0555 |
| coffee | 49 | 1e-6 | 0.2901 | 1e-4 (0.2051) | 0.2505 |

With 5 interleaved folds each fold trains on 80% of an already small set, and here the
choice lands too rough, once at the grid's bottom (an interpolating spline). P1 counted 3 of
36 single-equation pairs more than 1.2x worse, which fits this. The plan forbids tuning the
rule after these runs; a different rule (for example generalized cross-validation evaluated
on the same log grid, which is what SciPy intends but cannot reach) would need its own bar
and fresh recheck.

## Decision (the maintainer, 2026-12-16: "Ship the fix")

The fix ships in 1.4.0 as coded, with no change to the rule. P5's three alarms are limits of
the systems path (the S1 search miss and S6's shape alarms) and go into the README's limits,
as does the spline's tendency to come out too rough on a few dozen points.
