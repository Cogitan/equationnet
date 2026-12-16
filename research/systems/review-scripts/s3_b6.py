import platform; platform._wmi_query=lambda *a,**k:(_ for _ in ()).throw(OSError())
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import make_smoothing_spline
exec(open("s1_cases.py").read().split("def d4")[0].split("import numpy as np",1)[1].replace("from scipy.integrate import solve_ivp",""))
def poly_train(t,y,MAX_DEG=15,folds=10,seed=0):
    lo,hi=t.min(),t.max(); z=2*(t-lo)/(hi-lo)-1
    fold=np.random.default_rng(seed).permutation(len(y))%folds
    edge=(t==lo)|(t==hi); fold[edge]=-1
    V=lambda z,d: np.polynomial.chebyshev.chebvander(z,d)
    sol=lambda A,b: np.linalg.solve(A.T@A+1e-8*np.eye(A.shape[1]),A.T@b)
    best=(np.inf,0)
    for d in range(MAX_DEG+1):
        if d+1>=0.8*(~edge).sum()*(folds-1)/folds+edge.sum(): break
        err=0
        for k in range(folds):
            tr,te=fold!=k,fold==k
            if not te.any(): continue
            c=sol(V(z[tr],d),y[tr]); err+=np.sum((V(z[te],d)@c-y[te])**2)
        best=min(best,(err,d))
    d=best[1]; c=sol(V(z,d),y)
    return lambda tt: V(2*(tt-lo)/(hi-lo)-1,d)@c
def spl_train(t,y):
    lo,span=t[0],t[-1]-t[0]; s=make_smoothing_spline((t-lo)/span,y)
    return lambda tt: s((tt-lo)/span)
res={}
for k,(f,y0,T,cols,names) in cases.items():
    n=150; t=np.linspace(0,T,n)
    Y=solve_ivp(f,(0,T),y0,t_eval=t,rtol=1e-10,atol=1e-10,method="LSODA").y[cols]
    sig=0.01*np.ptp(Y,axis=1)
    nout=int(round(.2*n)); tr=np.arange(n)<n-nout; te=~tr
    rows=[]
    for seed in range(9101,9104):  # dev-like seeds, illustration only
        rng=np.random.default_rng(seed)
        D=Y+sig[:,None]*rng.standard_normal(Y.shape)
        sc={"truth":[], "poly":[], "spline":[]}
        for j in range(len(cols)):
            e_truth=(Y[j][te]-D[j][te])/sig[j]
            e_poly=(poly_train(t[tr],D[j][tr])(t[te])-D[j][te])/sig[j]
            e_spl=(spl_train(t[tr],D[j][tr])(t[te])-D[j][te])/sig[j]
            sc["truth"].append(e_truth); sc["poly"].append(e_poly); sc["spline"].append(e_spl)
        comb={m:np.sqrt(np.mean(np.concatenate(v)**2)) for m,v in sc.items()}
        per={m:[round(float(np.sqrt(np.mean(x**2))),2) for x in v] for m,v in sc.items()}
        rows.append((seed,{m:round(float(c),2) for m,c in comb.items()},per))
    print(k)
    for r in rows: print("  ",r)
