# Round 2 preregistration: "no real answer fits" without a noise level

*2026-12-13. Written after the development run (seeds 1997-1999, already used in
round 1 development) and before any run on seeds 3001-3003, 4001-4003 or 7001-7003
with these statistics. Source of the idea: the 2026-12-13 research scan
(an internal Cogitan research report, "AI and math breakthroughs for Cogitan", kill test 1; its local path removed for publication).*

## Why

Round 1 (RESULTS-R1.md) failed both noise-based tests. A stated noise level must be
right to about 10%, or right equations are called wrong (0.9x stated gave 6 and 11
false alarms of 36). An estimated noise level (order-4 differences of u, about 18
effective degrees of freedom at 50 points) is too uncertain to see a wrong equation at
5% noise: 15/30 caught. Both compare the fit's error with a separate number for the
noise. The tests here never form that number.

## Data, fits, code under test

Same generator and the same 6 right / 5 wrong equations as round 1
(bench/incomplete/validate.py `make`, `truth`), n 150 / 1% and n 50 / 5%. Classical fit
only (`models=["equation_fit"]`, split random, holdout 0.02, seed 0), as round 1.
Package: a frozen copy of commit 122ae39 (git archive, scratchpad), not the dev tree.
Check done: the full fit reproduces round 1's records exactly (rms and F on 3 dev
datasets).

## The two tests (r2.py, frozen with this file)

**R, residual ratio.** R = mean(res^2) / (0.5 mean(diff(res)^2)) on the full fit's
residuals over all n points. A wrong equation leaves a smooth misfit, which inflates
the numerator and mostly cancels in the neighbour differences. p-value by permuting
the residuals (9999 permutations, fixed generator). No noise level enters. Fitted
residuals of a right equation are slightly negatively correlated, so the permutation
null is conservative (dev: lowest p on a right equation 0.41).

**U, universal inference** (split likelihood ratio, sigma free). Null fit on the
even-indexed points (the one point fit() holds out of them is dropped from them),
Gaussian likelihood maximised over sigma. Alternative: smoothing spline on the odd
points, predictive SD from its leave-one-out errors there. Warn when
log T >= log(100). The LOO spread was chosen on dev data (the first version, SD from
order-4 differences on 25 points, gave log T of -9 to -13 on seed 1997).

ALPHA = 0.01 for both.

## Development (seeds 1997-1999; round 1 numbers on the same seeds for reference)

| test | right eq. warned | wrong 150/1% | wrong 50/5% | total wrong | linear drag |
|---|---|---|---|---|---|
| R residual ratio | 0/36 | 15/15 | 9/15 | **24/30** | 3/6 |
| U universal inference | 0/36 | 15/15 | 3/15 | 18/30 | 3/6 |
| round 1 estimated noise, alpha 0.01 | 0/36 | 14/15 | 1/15 | 15/30 | |
| round 1 noise stated exactly | 0/36 | 15/15 | 12/15 | 27/30 | |
| 1.5x line | 0/36 | 12/15 | 6/15 | 18/30 | |

Linear drag at 50/5% is caught by nothing (its misfit is 1.08-1.10x the noise).

## Bars (each test separately; grade2.py, frozen with this file)

PASS only if all hold:
1. At most 1 false alarm on the 36 right-equation datasets of EACH seed set:
   3001-3003, 4001-4003, 7001-7003 (7001-7003 never used by any equationnet test).
   (Round 1 asked for 0; with alpha 0.01 and 36 datasets an exactly valid test
   expects 0.36 per set, so 1 is allowed. This was stated in the scan report before
   the user's go.)
2. More than 18 of 30 wrong equations caught on 3001-3003 (the 1.5x line's count on
   the same data) AND on 7001-7003.

**Kill:** if both tests fail, no noise-free "no real answer fits" verdict; the noise
level is asked for and the 1.5x line stays. If one passes, it becomes the candidate
verdict for the product (a separate build step, own tests), described in words as
"the leftover error has a shape, which noise does not".

## Reported, not barred

- Per size, linear drag, fits not ok.
- **Correlated noise** (R assumes white noise): right equations only, seeds 7001-7003,
  AR(1) noise with lag-1 correlation 0.2 and the same SD, both sizes; false alarms
  of R and U out of 36. A high count means the verdict needs a "noise is independent
  from point to point" condition stated to the user.

## Runs

    python r2.py same_150_1pct.jsonl --n 150 --noise 0.01 --seeds 3001,3002,3003
    python r2.py same_50_5pct.jsonl  --n 50  --noise 0.05 --seeds 3001,3002,3003
    (val_*: 4001,4002,4003; fresh_*: 7001,7002,7003)
    python r2.py ar02_150_1pct.jsonl --n 150 --noise 0.01 --seeds 7001,7002,7003 --rho 0.2 --right-only
    python r2.py ar02_50_5pct.jsonl  --n 50  --noise 0.05 --seeds 7001,7002,7003 --rho 0.2 --right-only
    python grade2.py

## Outcome (appended after the run; bars above unchanged)

R PASS (0/36 false alarms on each set; 25, 25, 24 of 30 caught). U FAIL (16/30 on
3001-3003). Correlated noise at lag-1 0.2: R flagged 12/18 right equations at 150/1%
(two of three noise draws), 0/18 at 50/5%; U 0/36. So R becomes the candidate verdict
with the "noise is independent from point to point" condition stated to the user.
Details in RESULTS-R2.md.

---
*Note added 2026-12-14, for publication with equationnet 1.3.0 (the text above is
unchanged apart from the local path in the opening note). Round 1's records
(PREREG-R1.md, RESULTS-R1.md) are not released. The round-1 numbers used here are those
in the development table above and in RESULTS-R2.md, "Verdict".*
