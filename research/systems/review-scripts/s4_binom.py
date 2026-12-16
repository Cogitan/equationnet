import platform; platform._wmi_query=lambda *a,**k:(_ for _ in ()).throw(OSError())
from scipy.stats import binom
import numpy as np
print("B2: P(a perfectly calibrated 95% interval fails 85-98%) per system, 20 seeds x p constants")
fails=[]
for name,p in (("S1",4),("S2",2),("S3",3),("S4",2),("S5",4)):
    n=20*p; k=np.arange(n+1); cov=k/n
    pf=binom.pmf(k,n,.95)[(cov<.85)|(cov>.98)].sum()
    hi=binom.pmf(k,n,.95)[cov>.98].sum()
    fails.append(pf); print(f"  {name}: {n} intervals, P(fail)={pf:.3f} (above 98%: {hi:.3f})")
# P(0,1,>=2 systems fail), independence
from itertools import product
P=np.zeros(6)
for bits in product([0,1],repeat=5):
    pr=np.prod([f if b else 1-f for f,b in zip(fails,bits)]); P[sum(bits)]+=pr
print("  systems failing: 0 %.3f, 1 %.3f, >=2 %.3f"%(P[0],P[1],P[2:].sum()))
print("  same, if the 20 seeds act like 20 independent intervals per system (constants within a seed correlated):")
f20=[binom.pmf(k,20,.95)[(k/20<.85)|(k/20>.98)].sum() for k in [np.arange(21)]][0]; print("   per system P(fail) %.3f"%f20)
print("B4: P(at most 1 warning in 30) vs per-run false-alarm rate")
for q in (.005,.01,.02,.03,.05,.08): print(f"  q={q}: {binom.cdf(1,30,q):.3f}")
print("B1/B3: P(at least 29/30) vs per-run failure rate")
for q in (.01,.02,.05,.1): print(f"  q={q}: {binom.cdf(1,30,q):.3f}")
print("Missing a system that fails a fraction q of runs, 6 runs per system: P(no failure seen)")
for q in (.1,.2,.3): print(f"  q={q}: {(1-q)**6:.3f}  (with 26 runs: {(1-q)**26:.4f})")
print("B5 10/15: worst case if 2 whole W cases are uncatchable: max 9/15; if 1: max 12/15")
print("B6 12/15: if one system loses every run, max 12/15 -> one system can fail entirely and B6 still passes")
