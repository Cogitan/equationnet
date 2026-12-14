"""Writes coffee.csv, the README's "your own data" example: a simulated cooling curve,
Newton's law u' = -k (u - Ta) with Ta = 21.5, k = 0.0011 per second, u(0) = 90, sampled
every minute for an hour (61 points), noise 0.2 degrees (seed 2). Columns time_s, temp_C."""

from pathlib import Path

import numpy as np

t = np.arange(0, 3601, 60.0)
u = 21.5 + (90 - 21.5) * np.exp(-0.0011 * t)
u = u + 0.2 * np.random.default_rng(2).standard_normal(len(t))
lines = ["time_s,temp_C"] + [f"{a:.6g},{b:.6g}" for a, b in zip(t, u)]
(Path(__file__).parent / "coffee.csv").write_text("\n".join(lines) + "\n")
