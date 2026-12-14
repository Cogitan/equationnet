# P1 round: wall or drop the PINN and Polynomial + equation answers

*Frozen 2026-12-13, before any fresh-seed run. Script: `p1_run.py`. Code under test: the
dev tree at commit 1986db3 plus the uncommitted rules change (no-rules identity checked in
round 1), copied to a frozen folder before the run.*

## Why

P1 says every curve equationnet returns solves the typed equation. The classical fit's
curve does (it is the solver's output). The PINN's and the physics polynomial's do not:
the equation is a training penalty, so the curve can bend away from it, while the table
still reports the equation's constants from that curve. In the three 1.2.0 validation
records (bench/incomplete: note_150_1pct and note_50_5pct, seeds 1997-1999; fresh_150_1pct,
seeds 3001-3003), the right equations returned the classical fit in 36 of 36 every time,
but on the wrong (incomplete) equations a loose model was returned in 11, 7 and 12 of 30.
That is exactly the case where its curve is least likely to be a solution.

Dev check on one old dataset (T6 incomplete, seed 1997, 50 points / 5%, random split): today
returns the physics polynomial, k = 0.626, held-out error 0.252; the exact solution with
k = 0.626 (start value refitted) has held-out error 0.350. Its curve was not a solution.

## The two versions

- **wall**: each loose model's constants are handed to the classical fit as known values,
  which refits only the start values. The candidate becomes that exact solution: same name
  and constants, the exact solution's errors. A loose model with an unknown function, or
  missing a constant, cannot be converted and is removed.
- **drop**: the PINN and the physics polynomial are removed from the answer.

Both are scored from the same fits as **today** (the result as returned now): the pick,
the tied set, the "equation may be incomplete" note, and the constant warnings.

## Data

- Fresh synthetic: the 1.2.0 validation's 11 cases (6 right equations, 5 incomplete), random
  and forecast splits, seeds **5001, 5002, 5003** (never used), at 150 points / 1% and
  50 points / 5%: 66 datasets per size, 132 in all.
- Real data (bench/real, the 7 sets of FINDINGS_REAL.md, 16 runs): already seen, so reported
  and used only by rule D-b below, never as a fresh test.

## Decision (frozen)

**WALL is chosen if either:**
- **D-a.** In at least 7 of the 132 fresh datasets, a loose model's exact solution has a
  training error below 0.98 times the classical fit's: a real answer the classical search
  missed.
- **D-b.** On the real data, a constant warning ("not pinned down" or "models disagree")
  that today's result gives is kept by wall and lost by drop, in at least one run.

**Otherwise DROP** (simpler, and nothing measured is lost).

## Safety bars for the chosen version (frozen)

Per size (150/1% and 50/5%), on the fresh seeds:
- **S1.** Right equations (36 datasets): the classical fit is returned in all 36 (or in as
  many as today, if today misses any), and the incomplete note fires in 0 of 36.
- **S2.** Incomplete equations (30 datasets): the note fires in at least (today's count on
  the same fits) minus 2.
- **S3.** No returned answer is a loose model's own curve (by construction; counted).

If S1 or S2 fails, the chosen version does not ship as is; the round says so.

## Reported, no bar

- How often today returns a loose curve (the P1 violation count).
- For datasets where today returns a loose curve: the chosen version's pick and the ratio of
  its held-out error to today's (median, max). Honest answers may score worse.
- Time per fit saved by drop.

## Product change that follows (planned now, built only after grading)

- **DROP**: for equations in one variable without unknown functions, `models="all"` no
  longer runs the PINN or the physics polynomial; asked for by name, they are shown in the
  table as "not an answer: the equation is a training penalty, so this curve need not solve
  it", never picked, never used for constant warnings or the incomplete note. PDEs and
  unknown functions unchanged this round, and the README says so.
- **WALL**: same scope, but the conversion above is built into fit(): the PINN and the
  physics polynomial each return the exact solution for their constants.

## Outcome of the frozen round (graded 2026-12-13, grade_p1.txt)

- Decision: **DROP**. D-a: 0 of 132 fresh datasets had a loose model's exact solution
  training below 0.98x the classical fit. D-b: no warning on the real data depends on the
  loose models (coffee A, RLC c and k, pendulum c and k are flagged by all three versions).
- 150/1%: S1 PASS (36/36, 0 notes), S2 PASS (18 = today), S3 PASS (0; today 10 of 66).
- 50/5%: **S1 FAIL** as written: one note on a right equation (T1 forecast 5001), the same
  one today gives (classical 35/36 = today). **S2 FAIL**: 11 caught against today's 15.
  S3 PASS (0; today 14 of 66).
- So DROP does not ship as frozen. The 4 lost catches are all datasets where a loose curve
  was the only model beating the exact solution by more than the noise (3 of them T4, 2
  forecasts where the data-only models cannot compete): the loose curves are wrong answers
  but real evidence that the equation is wrong.

## Amendment A1 (frozen 2026-12-13, after the grade above, before any run on its seeds)

Designed after seeing the result, so it gets fresh seeds of its own.

**Yardstick version.** For equations in one variable without unknown functions, the PINN
and the physics polynomial still run, but as **yardsticks**: shown in the table, never
returned, never used for constant warnings. The pick and the tie set are judged among the
other models only (the same picks as DROP). The "equation may be incomplete" note still
compares the classical fit with every model, yardsticks included (the same notes as today).

**Test.** Built into the product (fit.py), run on fresh seeds **6001, 6002, 6003**, same 11
cases, both splits, 150/1% and 50/5% (132 datasets). "Today" is the same fit viewed with
the yardstick marks removed. Script: `a1_run.py`.

**Bars (per size):**
- **A1-S1.** Right equations: classical fit returned in at least as many of 36 as today; the
  incomplete note fires in no more of 36 than today.
- **A1-S2.** Incomplete equations: the note fires in at least as many of 30 as today.
- **A1-S3.** No returned answer is a yardstick.
- **A1-S4.** Real data (seen, a check only): the constant warnings equal today's in all 16 runs.
- **A1-S5.** The full test suite passes.

If any of A1-S1 to S3 fails, the yardstick version does not ship and P1 reports that.

## Outcome of A1 (graded 2026-12-13, grade_a1.txt)

A1-S1, S2, S3 PASS at both sizes; A1-S4 PASS (16/16). A1-S5 failed on the first run (one
round-1 test expected the rules note where the PINN is now a yardstick, an intended
change); after updating that test the whole suite passed (312 passed, 2 skipped). The
yardstick version ships in the dev tree. Details: RESULTS-P1.md.
