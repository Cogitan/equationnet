# Round 2 results: noise-free "no real answer fits" tests

Bars frozen in PREREG-R2.md, commit cb6735c, before seeds 3001-3003, 4001-4003 and
7001-7003 were run. Package frozen at commit 122ae39. Graded with `python grade2.py`.

## Verdict

| test | needs noise level? | right eq. flagged (3001 / 4001 / 7001 sets) | wrong eq. caught (3001 / 4001 / 7001) | bar |
|---|---|---|---|---|
| R, residual ratio | no | 0/36, 0/36, 0/36 | **25/30, 25/30, 24/30** | **PASS** |
| U, split likelihood (universal inference) | no | 0/36, 0/36, 0/36 | 16/30, 18/30, 20/30 | FAIL (16 on 3001-3003, needs > 18) |

For comparison on 3001-3003 (round 1): noise stated exactly, 27/30 caught with 4/36
false alarms; noise estimated, 15/30 with 0/36; the 1.5x line, 18/30 with 0/36.

R catches 15/15 wrong equations at 150 points and 1% noise on every set. At 50 points
and 5% noise it catches 9 or 10 of 15. Its misses are all at 50/5%: linear drag
(T3) 3/3 on every set, plus 1-2 each of T1 and T4. Linear drag at 50/5% is a misfit of
only 1.08-1.10x the noise, and nothing tested in either round catches it.

R is conservative on right equations: the lowest p-value on any of the 108 was 0.147
(alpha 0.01). U's highest log evidence on a right equation was -1.40 (warning at 4.61).
No fit failed.

## Correlated noise (reported, not barred)

Right equations only, seeds 7001-7003, AR(1) noise with lag-1 correlation 0.2 and the
same SD. Each seed is one noise draw shared by all six equations, so each size has
three independent noise draws, not 18.

| size | R flagged | U flagged |
|---|---|---|
| 150 points, 1% | **12/18** (draws 7001 and 7002: all six; 7003: none) | 0/18 |
| 50 points, 5% | 0/18 (lowest p 0.021) | 0/18 |

This is what the maths predicts. R compares the scatter of the residuals to the scatter
of their point-to-point differences. Correlated noise has smaller differences, so R
sits near 1/(1 - 0.2) = 1.25 even when the equation is right. At 150 points the
test is sharp enough to call that. **R cannot tell "the equation misses something"
from "the noise is not independent from point to point".** Real bench data often has
correlated noise: oversampling, filtering, slow drift.

U is untouched by this level of correlation but is too weak at 50 points to pass.

## What this means for the product

R passes, so under the prereg it is the candidate noise-free verdict, built in a
separate step with its own tests. The correlated-noise result fixes how it must be
worded. Not "no real answer fits", but in words:

> The leftover error has a shape that independent noise does not. Either the equation
> is missing something, or your noise is correlated from point to point (filtering,
> oversampling, drift). If you know your noise level, give it, and the check will use
> it instead.

The build step should also report R alongside the 1.5x line rather than replace it, and
state when R is not run (too few points). No build work was done in this round.

## Files

- Records: same_*, val_*, fresh_*, ar02_* (.jsonl and .log); dev_* from before the freeze.
- Code: r2.py, grade2.py (unchanged since cb6735c).

---
*Note added 2026-12-14, for publication with equationnet 1.3.0. Round 1's records
(PREREG-R1.md, RESULTS-R1.md) are not released; the round-1 comparison numbers are in the
"Verdict" section above. Local paths in r2.py, build_check.py (and p1/p1_run.py,
p1/a1_run.py) were made relative to the script, and one local path was removed from
PREREG-R2.md's opening note. No logic or result changed.*
