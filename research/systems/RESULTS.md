# Systems of equations: validation results (stage 4, 2026-12-14)

Run: `harness.py validate A` and `validate B` at commit 2d8b001 (code frozen at 4e4ddaf,
amendments A1 and A2 applied before any validation seed). 248 runs, all on this machine,
alone, no run crashed. Records: validation/block_A.jsonl (72), validation/block_B.jsonl
(176); grades: validation/grades.txt, from grade.py. Validation seeds and the held-out
cases S6 and W6 were first fitted in this run.

## Verdict: every frozen bar passes

| bar | result | bar |
|---|---|---|
| B1 finishes, validation | 35/36 | >= 35 |
| B1 finishes, coverage | 20/20 for every system | >= 19 each |
| B2 error bars (misses of +-1.96 SE) | S1 5/80, S2 3/40, S3 6/60, S4 3/40, S5 6/80, S6 5/140; U 7/80 | <= 9, 6, 7, 6, 9, 14; U <= 9 |
| B3 finds the best fit, validation | 35/36 | >= 35 |
| B3, coverage | 20/20 except S5 19/20; U 20/20 | >= 19 each |
| B4 false alarms on right systems | 0/36 | <= 2 |
| B5 catches, 150 points 1% | 18/18 | >= 16 |
| B6 names the listed equation and no other | 17/18 | >= 15 |
| B7 forecast within 1.5 noise units | 18/18 | >= 15 |
| B7 forecast below the best data-only model | 18/18 | >= 15 |
| B8 single equations unchanged | 369 tests pass; examples reproduce (RESULTS-DEV.md) | pass |

No kill rule fires. K1 (B1, B3) passes with no margin on the validation runs: both are
35/36, because of the one run below.

## What did not go right

1. **S5, seed 9202, 50 points, 5%: the classical fit finished but returned no
   predictions.** t = 0 was a held-out point. The fit starts at the first training time
   (t = 2.04), so predicting t = 0 means solving backwards, and the FitzHugh-Nagumo
   equations blow up backwards in time. One failed backward solve also blanks the forward
   predictions, so every held-out point came back NaN and the fit was marked failed. Its
   constants were close to the truth (Iext 0.580 against 0.586, a 0.709 against 0.715).
   Counted as not finished in B1 and as a miss in B3. Not fixed in this run (the code
   was frozen); fixed afterwards under amendment A3 and rechecked on fresh seeds: see
   "After the run: the fix and its recheck" below. The grades above stand as recorded.
2. **S5, coverage seed 9315: one search miss with confident wrong constants.** The
   search ended in a nearby valley (stat 8.0 against the 3.84 line). The constants Iext
   and a are 10 and 13 standard errors from the truth, and the leftover-shape check saw
   nothing (p 0.87, 0.22). This one fit is why S5's RMS z is 2.10; without it, 1.12 over
   the other 76 intervals. B2 counts misses, and S5 has 6 of 80 (bar 9), so it passes.
3. **Naming an equation on the forecast split is unreliable: 4/18** (incomplete systems,
   150 points, 1%). On that split the per-equation fits are judged on rows outside their
   training window as well, and most runs name every equation. B6 is graded on the random
   split, as frozen. At 50 points and 5%: 11/18.
4. **B7 control: the incomplete systems also beat the data-only models in 7 of 18
   forecasts** (W2 seed 9203, W3 all three, W5 all three; none within 1.5 noise units).
   As the plan says, the README must state that beating data-only models on a forecast
   does not make a system right: the polynomial, spline and network extrapolate badly.

## Reported numbers (no bar)

- B5 at 50 points and 5%: 13/18 incomplete runs warn (the 1.5x line alone 6/18); the
  review expected the misfits there to sit near the noise.
- B9, median default fit (all four models, checks included): S1 14 s, S2 8 s, S3 14 s,
  S4 5 s, S5 37 s, S6 12 s at 150 points. Incomplete systems are slower when the
  per-equation check runs: W3 103 s, W5 152 s, W6 56 s.
- The noise estimate over the true sigma on right systems: 0.82 to 1.21 at 150 points,
  0.69 to 1.54 at 50.
- Every right-system fit returned the lowest-cost fit (the tie rule never chose another).

## B7 forecast errors (noise units: classical vs best data-only)

S1 1.20/36.5, 1.01/42.4, 1.05/53.2; S2 1.06/1.87, 1.03/1.84, 0.88/1.07; S3 0.97/4.88,
0.98/5.44, 0.92/6.99; S4 0.94/4.89, 0.96/0.99, 1.13/16.8; S5 1.01/62.2, 0.90/50.3,
0.99/73.9; S6 1.03/1.33, 1.03/5.47, 0.89/1.26.

## After the run: the fix and its recheck (amendment A3, 2026-12-15)

The fix (PLAN.md, amendment A3): a failed solve now gives NaN only at the times it did not
reach, and a held-out point before the first training time that the equations cannot be
solved back to is left out of every model's score, with a note saying how many and when.
A fitted start at the earliest time was tried first and dropped: on S5 seed 9202 it tied
at v(0) = -38 against a true -0.87, because the equations forget their start within
about 2 time units.

S5, seed 9202, 50 points, 5%, rerun: the classical fit scores 0.91 noise units (t = 0
left out of every model's score) and is returned as the best model.

Recheck on seeds no earlier stage used (recheck.py; recheck/recheck.jsonl, grades.txt).
36 runs: S1-S6, 150 points/1% and 50 points/5%, the first 3 seeds from 9400 whose split
holds out the first row, default models. The lines were set in A3 before the run.

| Check | Result | Needed |
|---|---|---|
| R1: the equation fit finishes | 36/36 | 35 |
| R2: false alarms | 0/36 | at most 2 |
| R3: the search finds the best fit (B3's test) | 36/36 | 35 |
| R4: the 6 block A runs at seed 9201, 150 points, 1%, rerun | 6/6 match stored scores and constants to 1e-9 | 6 |

The new path ran in 2 of the 36: S5 seeds 9400 and 9407, 50 points, 5%, where t = 0 could
not be reached. Both fits finished with every constant within 1.5 standard errors of the
truth and held-out scores of 0.91 and 0.57 noise units. Median classical held-out score
over the 36: 1.01 noise units.

Every R line passes, so per A3 the fix ships with stage 5.

