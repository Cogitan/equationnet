import platform; platform._wmi_query=lambda *a,**k:(_ for _ in ()).throw(OSError())
import numpy as np
from scipy.integrate import solve_ivp
exec(open("s1_cases.py").read().split("for k,(f,y0")[0].split("import numpy as np",1)[1].replace("from scipy.integrate import solve_ivp",""))
for k,(f,y0,T,cols,names) in cases.items():
    for n,pct in ((150,.01),(50,.05)):
        t=np.linspace(0,T,n); Y=solve_ivp(f,(0,T),y0,t_eval=t,rtol=1e-10,atol=1e-10,method="LSODA").y[cols]
        out=[]
        for j,nm in enumerate(names):
            sig=pct*np.ptp(Y[j]); r_all=[]; r_tr=[]
            for s in range(30):
                rng=np.random.default_rng(1000+s); y=Y[j]+sig*rng.standard_normal(n)
                keep=np.sort(np.random.default_rng(2000+s).permutation(n)[int(round(.2*n)):])
                r_all.append(d4(y)/sig); r_tr.append(d4(y[keep])/sig)
            r_all,r_tr=np.array(r_all),np.array(r_tr)
            out.append(f"{nm}: all pts med {np.median(r_all):.2f} [{r_all.min():.2f},{r_all.max():.2f}]  training-only (uneven) med {np.median(r_tr):.2f} [{r_tr.min():.2f},{r_tr.max():.2f}]")
        print(k,n,pct," | ".join(out))
