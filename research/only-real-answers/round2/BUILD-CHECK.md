# Build check: the leftover-shape warning as shipped

Written and committed before the run.

Round 2 validated the residual ratio with the classical fit trained on 98% of the points
(holdout 0.02). The product default is holdout 0.2: the classical fit is trained on 80%,
and the check uses its residuals on all points (the held-out 20% are prediction errors).
This check runs the shipped code (fit.py `_shape_check`, `Result.shape_notes`) at the
default, models=["equation_fit"] (the check depends on nothing else).

Seeds 8001-8003, never used by any equationnet test. Sizes 150/1% and 50/5%.

Bar, same as round 2: at most 1 of the 36 right-equation datasets warned; more than 18 of
the 30 wrong-equation datasets warned. If it fails, the warning ships only when the
classical fit is trained on all points (cv > 1), or not at all.

At the validated settings the shipped code reproduces round 2's records exactly
(T5 incomplete seed 3001 150/1%: R 21.3056, p 0.0001; T6 correct: R 0.99900, p 0.4697).

    python build_check.py build_150_1pct.jsonl --n 150 --noise 0.01
    python build_check.py build_50_5pct.jsonl  --n 50  --noise 0.05

## Outcome (appended after the run; bar above unchanged)

**PASS.** Right equations warned 0/36 (lowest p 0.29 at 150/1%, 0.031 at 50/5%). Wrong
equations warned 26/30: 15/15 at 150/1%, 11/15 at 50/5% (missed: linear drag T3 on all
three seeds, T1 seed 8002 at R 1.45). All 66 fits ran the check.

One fix to this script before any seed was graded: the first launch stopped on the first
record (a key clash, `n` passed twice); nothing was written, and it was rerun unchanged
otherwise.

## Rerun on the 1.3.0 code (appended 2026-12-14)

The run above used the code before equationnet 1.3.0's two number fixes (standard errors
on a column-scaled Jacobian; ODE solver tolerance scaled to the data). Rerun unchanged on
the 1.3.0 code, same seeds 8001-8003 (no longer fresh; this is a reproduction check):
`build2_150_1pct.jsonl`, `build2_50_5pct.jsonl`. All 66 records match the first run
(same warnings, residual ratios within 0.1%): right equations warned 0/36, wrong equations
caught 26/30.
