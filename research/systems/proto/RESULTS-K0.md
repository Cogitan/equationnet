# Stage 1 prototype and kill rule K0 (2026-12-14)

Dylan, 2026-12-14: "Yes, start it" (after the plan was committed as 5daf1e5, bars frozen).

## Verdict: K0 PASSED

K0 (PLAN.md): the joint classical fit and the oracle, outside the package, on development
seeds 9101-9103 at 150 points and 1%; stop if B3's rule fails on more than one of S1-S5.

B3's rule held on all 15 runs: 2 * (cost_lowest - cost_oracle) / s2 was at most 0.04
(limit 3.84). Negative values (S3, down to -0.23) mean the search found a slightly lower
cost than the oracle fit started at the truth. The second valley check (lowest cost at
most the unfitted cost at the truth plus 0.5 * s2) also held on all 15. Records:
k0.jsonl.

Not graded, for information: the same 15 at 50 points and 5% also all held (statistic at
most 0.08; dev_50_5pct.jsonl). Constants there are off by up to 22% (S5, seed 9101), which
is noise at that size: the oracle fit lands in the same place.

Wall time of the classical fit (search, all full fits; oracle not included), 150 points:
1.3 to 2.2 s (S4), 2.4 to 6.1 s (S2), 6.5 to 29.5 s (S5), 8.3 to 9.0 s (S1), 13.4 to
17.1 s (S3).

## What changed in the prototype on development seeds (allowed by PLAN.md)

1. **A solve that never ended.** The first full run stalled on S1: an extreme random guess
   (constants up to 100) made LSODA crawl. Added the package's own guards: a blow-up stop
   (any state past 100 times the largest data value) and a work limit per solve (20,000
   right-hand-side calls). After this, one S1 run took 5 s.
2. **SIR at 50 points and 5%** (the review's item 13 prediction). On seed 9101 the
   smoothed infected count at the first time was -37.5 (true 4.8, noise 23.7), so the
   simulated epidemic never started; the fit returned beta 60.8 and gamma 30.0 (statistic
   7,923). Fix: a third start-value option. A start whose sign disagrees with at least 90%
   of its column is replaced by 1% of the column's largest value, with the data's sign.
   It is tried next to the other two options, not instead of them. After it, all three
   seeds match the oracle. K0 was graded after this change, on the final prototype.

## Development looks

- **Noise estimate, S5's v at 50 points and 5%** (review item 7): 1.39, 1.57 and 1.22 times
  the true noise on the three development seeds (one beyond the 1.5x Q0 claim). At 150
  points and 1%: 1.03 to 1.08. As the plan says, the estimator stays and the ratio is
  recorded per run.
- **Every other column**: 0.69 to 1.27 at 50 points, 0.77 to 1.14 at 150.

## A finding about make_data.py (proposed amendment A1, not applied)

The noise for a column comes from `default_rng([seed, 1])`, and every system draws its
columns from that same stream. So with one seed, S1's R column and S4's A column get the
same standard-normal draws (visible in the records: the noise ratios of the first column
repeat across systems, e.g. 1.05 on seed 9101 everywhere). Each system is graded on its
own, so no bar is wrong because of this. It does make the five systems' results less
independent than they look when counts are pooled (B1's 35 of 36, B4's 2 of 36).

Proposed amendment A1, to be committed before any validation seed is run: draw noise from
`default_rng([seed, 1, k])`, where k is the case's position in `CASES` (S1 = 0, ...).
Truth jitter has the same pattern (`[seed, 2]`) and would get the same k. No bar changes.

## Files

proto.py (the prototype), run_dev.py (this run), devlook_noise.py, k0.jsonl,
dev_50_5pct.jsonl, s2_50_910x.json (the SIR start check after the fix).
