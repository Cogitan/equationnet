"""Writes predator_prey.csv, the README's systems example: simulated rabbits and foxes,
Lotka-Volterra R' = a R - b R F, F' = c R F - d F with a = 1, b = 0.1, c = 0.075, d = 1.5,
R(0) = 10, F(0) = 5, sampled 100 times from t = 0 to 15, noise standard deviation 0.5 on R
and 0.3 on F (seed 3). Columns t, R, F. Also copied into the package (en.example_data)."""

from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

a, b, c, d = 1.0, 0.1, 0.075, 1.5
t = np.linspace(0, 15, 100)
s = solve_ivp(lambda tt, y: [a * y[0] - b * y[0] * y[1], c * y[0] * y[1] - d * y[1]], (0, 15),
              [10.0, 5.0], t_eval=t, method="LSODA", rtol=1e-10, atol=1e-12)
rng = np.random.default_rng(3)
R = s.y[0] + 0.5 * rng.standard_normal(len(t))
F = s.y[1] + 0.3 * rng.standard_normal(len(t))
lines = ["t,R,F"] + [f"{x:.6g},{y:.6g},{z:.6g}" for x, y, z in zip(t, R, F)]
here = Path(__file__).parent
for out in (here / "predator_prey.csv", here.parent / "src" / "equationnet" / "data" / "predator_prey.csv"):
    out.write_text("\n".join(lines) + "\n")
