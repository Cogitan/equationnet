import platform; platform._wmi_query=lambda *a,**k:(_ for _ in ()).throw(OSError())
import numpy as np, time
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
# W4 lower bound: A target alone, exponential fit to Michaelis-Menten decay
t=np.linspace(0,30,150)
A=solve_ivp(lambda tt,y:[-y[0]/(2+y[0])],(0,30),[10],t_eval=t,rtol=1e-11,atol=1e-12).y[0]
sig=0.01*np.ptp(A); best=(np.inf,0)
for k in np.exp(np.linspace(np.log(0.01),np.log(5),4000)):
    e=np.exp(-k*t); A0=(e@A)/(e@e); m=np.sqrt(np.mean((A0*e-A)**2))/sig; best=min(best,(m,k))
print("W4 A-only best exponential misfit RMS/sigma %.2f at k1=%.3f"%best)
# W1: more starts, 150 pts
t=np.linspace(0,15,150)
Y=solve_ivp(lambda tt,y:[y[0]*(1-y[0]/30)-.1*y[0]*y[1], .075*y[0]*y[1]-1.5*y[1]],(0,15),[10,5],t_eval=t,rtol=1e-10,atol=1e-10).y
sg=0.01*np.ptp(Y,axis=1)
def r(th):
    a,b,c,d,R0,F0=th
    s=solve_ivp(lambda tt,y:[a*y[0]-b*y[0]*y[1], c*y[0]*y[1]-d*y[1]],(0,15),[R0,F0],t_eval=t,rtol=1e-8,atol=1e-8,method="LSODA")
    if not s.success or s.y.shape[1]!=len(t): return np.full(Y.size,1e3)
    return ((s.y-Y)/sg[:,None]).ravel()
rng=np.random.default_rng(5); out=[]; t0=time.time()
starts=[[1,.1,.075,1.5,10,5]]+[[*np.exp(rng.normal(0,1,4))*[1,.1,.075,1.5],*Y[:,0]] for _ in range(14)]
for s0 in starts:
    if time.time()-t0>60: break
    with np.errstate(all="ignore"):
        f=least_squares(r,s0,x_scale="jac",max_nfev=200)
    out.append((f.cost,np.sqrt((f.fun.reshape(2,-1)**2).mean(1)),np.round(f.x,3)))
out.sort(key=lambda z:z[0]); print("W1 best 3:",*[(round(c,1),np.round(m,2),x) for c,m,x in out[:3]],sep="\n ")
print("starts done",len(out))
