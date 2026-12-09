"""Why the "equation may be incomplete" line is a size check, not a significance test
(TESTPLAN.md, "1.2.1"). No fitting by equationnet; noiseless curves and expected values.

For a decay typed as one exponential plus offset, the classical fit's held-out RMS error
is about sqrt(sigma^2 + m^2), where m is the RMS misfit of the best single exponential and
sigma the noise; the lowest (flexible) model's is about sigma. The ratio
sqrt(1 + (m/sigma)^2) reaches the 1.5x margin only when m >= 1.118 sigma, whatever the number
of points N. A model comparison sees N (m1^2 - m2^2) / sigma^2 instead, where m2 is the misfit
of the alternative (here a double exponential plus offset), which grows with N. Expected
BIC gain of the double exponential: that, plus 2 (the two extra constants also fit noise),
minus 2 ln N (BIC's penalty for them); above 10 is the usual "very strong" (Kass and Raftery,
J. Am. Stat. Assoc. 90, 773 (1995)). All values are expected values; single noisy fits
scatter around them, most with few held-out points.

    python bench/incomplete/size_vs_significance.py
"""
import numpy as np
from scipy.optimize import curve_fit

T1 = 1.0
TRUTHS = {
    "two-exponential (0.7, 0.3 at T1/5)": lambda t: 0.7 * np.exp(-t / T1) + 0.3 * np.exp(-t / (T1 / 5)),
    "quasiparticle form (n=1, tau=T1)": lambda t: np.exp(-t / T1 + (np.exp(-t / T1) - 1)),
    "stretched (beta=0.8)": lambda t: np.exp(-(t / T1) ** 0.8),
}


def single(t, a, tau, b):
    return a * np.exp(-t / tau) + b


def double(t, a1, tau1, a2, tau2, b):
    return a1 * np.exp(-t / tau1) + a2 * np.exp(-t / tau2) + b


def misfit(model, p0, t, y):
    best = None
    for scale in (1.0, 0.3, 3.0):                       # a few starts; keep the best
        q = [v * scale if i % 2 == 1 else v for i, v in enumerate(p0)]
        try:
            p, _ = curve_fit(model, t, y, p0=q, maxfev=40000)
        except RuntimeError:
            continue
        r = np.sqrt(np.mean((model(t, *p) - y) ** 2))
        best = r if best is None else min(best, r)
    return best


print(f"{'truth':38s} {'N':>4s} {'sigma':>6s} {'held-out ratio':>15s} {'expected dBIC':>14s}")
for name, f in TRUTHS.items():
    for n in (51, 201):
        t = np.linspace(0, 5 * T1, n)
        y = f(t)
        amp = y.max() - y.min()
        m1 = misfit(single, [1.0, T1, 0.0], t, y) / amp
        m2 = misfit(double, [0.5, T1, 0.5, T1 / 4, 0.0], t, y) / amp
        for s in (0.01, 0.03):
            ratio = np.sqrt(1 + (m1 / s) ** 2)
            dbic = n * (m1 ** 2 - m2 ** 2) / s ** 2 + 2 - 2 * np.log(n)
            print(f"{name:38s} {n:4d} {100 * s:5.0f}% {ratio:15.2f} {dbic:14.1f}")
