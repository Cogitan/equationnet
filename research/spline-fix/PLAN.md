# The smoothing-spline baseline: fix and recheck (2026-12-15)

Written before the fix is coded and before any run below. Nothing in "Bars" may be changed
after a run has started.

## The problem

The data-only smoothing spline (templates.py, SPLINE_DATA, one input variable) rescales
the input to 0-1 and lets SciPy 1.17.1's `make_smoothing_spline` choose the smoothness
by generalised cross-validation. SciPy searches the smoothness `lam` with a bounded scalar
search on (0, n), which cannot reach the small values (below about 1e-5 on a 0-1 scale)
that wavy data need. The spline then comes out far too smooth. The rescale came in at
184ab79 (2026-11-16), so every release from 1.0.0 to 1.3.1 has it.

Seen so far (this is the evidence that led to the fix, so none of it counts as a test):
- The predator-prey example (Lotka-Volterra, 100 points on t 0-15): the shipped spline
  scores 10.98 on R against 0.67 for the same SciPy call on the raw times.
- The 108 systems validation runs (research/systems/validation): on the random split
  the shipped spline is more than 2x worse than a 5-fold log-grid cross-validated spline
  in 20 of 72 runs (12 of 36 right systems; worst S1 9203, 24.5 against 1.3 noise
  units). On the forecast split it is better (median ratio 0.27): an over-smooth spline
  extrapolates more gently.
- Not measured: single equations.

## The fix (fixed now, before any run)

In SPLINE_DATA, one input variable only (the thin-plate path is untouched):
- Keep the 0-1 rescale, so the choice does not depend on the time unit.
- Choose `lam` by 5-fold cross-validation over the distinct input values (values
  averaged at repeated inputs, as now), folds interleaved in sorted order (point i goes
  to fold i mod 5), over the grid lam = 10^k for k = -14, -13.5, ..., 4 (37 values),
  scored by the sum of squared held-out errors. The lowest error wins; ties go to the
  larger lam (smoother). The final spline is fitted on all points with that lam.
- With fewer than 10 distinct input values, the spline falls back to SciPy's own choice,
  as now (a 5-fold split needs at least 5 training points per fold).
- Nothing else changes: the systems path's internal splines (start values, the
  localization check) already work on the raw times and are not touched.

## Fresh data (never used by any earlier run)

- Single equations: bench/incomplete/validate.py, its 6 right and 5 wrong equations,
  seeds 3101-3103, random and forecast splits, 150 points at 1% and 50 points at 5%.
  132 fits, default models.
- Systems: research/systems harness, seeds 9500-9502.
  - Block A: the 12 systems (S1-S6 right, W1-W6 wrong) x 150 points/1% and 50
    points/5% x 3 seeds, random split, default models. 72 runs.
  - Block B: the 12 systems x 3 seeds, forecast split, 150 points/1%, default models.
    36 runs.

Expected time: about 50 minutes for the single equations and about 70 for the systems,
one process at a time, never next to the test suite.

## Bars

- **P1 the spline itself** (spline alone, old and new on the same training points; cheap):
  over every fresh dataset above, every measured quantity, random split, scored as held-out
  RMS error in units of the noise SD used to make the data:
  - the new spline is more than 1.2x worse than the old in at most 5% of the
    (dataset, quantity) pairs, and
  - the median of new / old is at most 1.0.
  - Reported, not barred: the forecast split (expected to get worse; see above), and the
    count of pairs where the new spline is more than 2x better.
- **P2 unit-free**: multiplying the times by 1e-6 or by 1e6 changes the new spline's
  predictions by at most 1e-6 relative (a test).
- **P3 single equations, the warning** (the 1.2.0 bars, same cases, fresh seeds): right
  equations warn in at most 2 of the 72 right-equation fits, and wrong equations warn in
  at least 12 of the 30 wrong fits at 150 points. The 50-point hit count is reported.
- **P4 single equations, the pick**, reported, not barred: how often the classical fit
  is returned, tied, or beaten, for right and wrong equations, next to the 1.2.0 fresh
  records (seeds 3001-3003, old spline), so a reader can see what moved.
- **P5 systems, no false alarms** (B4 on fresh seeds): on the 36 right-system block A
  runs, any check warns in at most 2.
- **P6 systems, catches** (B5 on fresh seeds): on the 18 wrong-system block A runs at 150
  points and 1%, at least 16 warn at system level. The 50-point count is reported.
- **P7 systems, the equations help** (B7 on fresh seeds): on the 18 right-system block B
  runs, the classical fit's forecast error is at most 1.5 noise units in at least 15, and
  below the best data-only model's in at least 15. W1-W6 reported as the control.
- **P8 everything else**: the full test suite passes (run alone). The recorded examples
  (coffee, spring) are rerun; any change is listed line by line and must be limited to
  the spline's row, the tie marks and lines that quote data-only scores.

## If a bar fails

The fix does not ship as it is, and the failure goes to Dylan. The grid, the folds and
the fallback are not tuned after seeing these runs.
