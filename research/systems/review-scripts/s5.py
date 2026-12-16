import platform; platform._wmi_query=lambda *a,**k:(_ for _ in ()).throw(OSError())
from scipy.stats import binom, chi2
for n in (20,40,60,80):
    k=int(binom.ppf(0.99,n,0.05)); print(n,"intervals: 99th pct misses",k,"-> coverage floor",round(1-k/n,3),
      "| P(misses>k)",round(1-binom.cdf(k,n,.05),4), "| P(misses>k) if true coverage 85%:",round(1-binom.cdf(k,n,.15),3))
# rms z band from chi2 for n draws
for n in (40,60,80):
    lo,hi=chi2.ppf(.005,n),chi2.ppf(.995,n); print(n,"rms z 99% band (independent):",round((lo/n)**.5,3),round((hi/n)**.5,3))
