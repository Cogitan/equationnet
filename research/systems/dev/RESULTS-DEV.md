# Systems stage 2: development shakedown (2026-12-14)

The package's `en.fit` on a list of equations (src/equationnet/system.py), run by
`harness.py dev poly,spline,equation_fit`: S1-S5 and W1-W5, development seeds 9101-9103,
150 points, 1% noise, random split. Records: harness_dev.jsonl. Not graded: validation
seeds and S6/W6 were not touched. These runs come after both amendment A2 fixes.

## Right systems (S1-S5, 15 runs)

- B3 (search against a fit started at the truth): 15/15 pass, largest stat 0.00 (S5 seed
  9103: -0.07, the search beat the oracle).
- Warnings: 0/15. Held-out ratio 1.00 to 1.01; every per-target shape p is above 0.067,
  against a cut of 0.005 (two targets) or 0.0033 (three).
- Returned model: the classical fit in 15/15.
- Time per run (the three models plus checks): S4 1.4-1.7 s, S2 4.9-7.5 s, S1 8.7-17.5 s,
  S3 10.2-12.5 s, S5 10.2-19.2 s.

## Incomplete systems (W1-W5, 15 runs)

- System-level warning: 15/15. The shape check fires on every target of every run; the
  1.5x line fires in 13 (W3, all seeds, and W5 seed 9103: the classical fit is still the
  lowest held-out error, ratio 1.00, so only the shape check catches them).
- Localization, named equation (B6 counts the listed equation and no other; W4 counts A, B
  or both):

| case | listed | 9101 | 9102 | 9103 |
|---|---|---|---|---|
| W1 | R | R | R, F (miss) | R |
| W2 | I | I | I | I |
| W3 | x1 | x1 | x1 | x1 |
| W4 | A or B | A, B | A, B | A, B |
| W5 | v | v, w (miss) | v | v |

  13/15 on development. B6's bar is at least 15 of 18 (83%); 13/15 is 87%.
- Time: W3 72-288 s and W5 47-188 s per run, nearly all in the localization fits
  (second-order and stiff equations solved with spline inputs). W1, W2, W4: 5-29 s.

## Forecast split, neural network included (B7 look, 2 runs)

- S4 seed 9101: combined forecast error, noise units: classical 0.82, network 45.4,
  spline 66.9, polynomial 1852. The network runs in the systems path.
- S1 seed 9101: the classical fit is returned; B3 passes.

## Single equations (B8)

- Full suite after the build: 369 passed (348 before, plus 21 in tests/test_system.py), in
  10 min, run alone.
- examples/coffee_output.txt reruns the same except times and the network's fourth digit.
  examples/spring_output.txt reruns the same except the network's error: 0.2491 now against
  0.2913 recorded. The last commit, before any systems code, also gives 0.2491 on this
  machine (twice, deterministic), so the systems work does not cause it; the recorded value
  came from a different run state.

## Not run on development

- 50 points, 5% (reported only in the plan).
