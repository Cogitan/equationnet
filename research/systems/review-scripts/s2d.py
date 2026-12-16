import platform; platform._wmi_query=lambda *a,**k:(_ for _ in ()).throw(OSError())
import numpy as np
from scipy.integrate import solve_ivp
for n,pct in ((150,.01),(50,.05)):
    t=np.linspace(0,30,n)
    A=solve_ivp(lambda tt,y:[-y[0]/(2+y[0])],(0,30),[10],t_eval=t,rtol=1e-11,atol=1e-12).y[0]
    sig=pct*np.ptp(A); best=(np.inf,0)
    for k in np.exp(np.linspace(np.log(0.01),np.log(5),4000)):
        e=np.exp(-k*t); A0=(e@A)/(e@e); m=np.sqrt(np.mean((A0*e-A)**2))/sig; best=min(best,(m,k))
    print(n,pct,"W4 A-only best exponential: misfit RMS/sigma %.2f at k1=%.3f (lower bound for target A)"%best)
