import platform; platform._wmi_query=lambda *a,**k:(_ for _ in ()).throw(OSError())
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
def sim(f,y0,t,p):
    s=solve_ivp(lambda tt,y: f(tt,y,*p),(t[0],t[-1]),y0,t_eval=t,rtol=1e-9,atol=1e-9,method="LSODA")
    return s.y if s.success and s.y.shape[1]==len(t) else None
# truths
W={}
W["W1"]=dict(truth=lambda t,y: [1.0*y[0]*(1-y[0]/30)-0.1*y[0]*y[1], 0.075*y[0]*y[1]-1.5*y[1]], y0=[10,5],T=15,obs=[0,1],
  typed=lambda t,y,a,b,c,d: [a*y[0]-b*y[0]*y[1], c*y[0]*y[1]-d*y[1]], p0=[1,.1,.075,1.5], ic_idx=[0,1], names=["R","F"])
def seir(t,y): S,E,I,R=y; return [-.5*S*I/1000, .5*S*I/1000-.3*E, .3*E-.1*I, .1*I]
W["W2"]=dict(truth=seir,y0=[995,0,5,0],T=60,obs=[0,2,3],
  typed=lambda t,y,beta,gamma: [-beta*y[0]*y[1]/1000, beta*y[0]*y[1]/1000-gamma*y[1], gamma*y[1]], p0=[.5,.1], names=["S","I","Rc"])
W["W3"]=dict(truth=lambda t,y: [y[1],-.1*y[1]-1*y[0]-.2*(y[0]-y[2])-0.5*y[0]**3, y[3], -.1*y[3]-1*y[2]-.2*(y[2]-y[0])],
  y0=[1,0,0,0],T=40,obs=[0,2], typed=lambda t,y,c,k,g: [y[1],-c*y[1]-k*y[0]-g*(y[0]-y[2]), y[3], -c*y[3]-k*y[2]-g*(y[2]-y[0])],
  p0=[.1,1,.2], names=["x1","x2"], full_ic=True)
W["W4"]=dict(truth=lambda t,y: [-1*y[0]/(2+y[0]), 1*y[0]/(2+y[0])-.15*y[1]], y0=[10,0],T=30,obs=[0,1],
  typed=lambda t,y,k1,k2: [-k1*y[0], k1*y[0]-k2*y[1]], p0=[.5,.15], names=["A","B"])
W["W5"]=dict(truth=lambda t,y: [y[0]-y[0]**3/3-y[1]+.5, .08*(y[0]+.7-.8*y[1])], y0=[-1,1],T=100,obs=[0,1],
  typed=lambda t,y,q,I0,e,a,b: [y[0]-q*y[0]-y[1]+I0, e*(y[0]+a-b*y[1])], p0=[0.5,.5,.08,.7,.8], names=["v","w"])
rng=np.random.default_rng(0)
for k,c in W.items():
    for n,pct in ((150,.01),(50,.05)):
        t=np.linspace(0,c["T"],n)
        Y=solve_ivp(c["truth"],(0,c["T"]),c["y0"],t_eval=t,rtol=1e-10,atol=1e-10,method="LSODA").y[c["obs"]]
        sig=pct*np.ptp(Y,axis=1)
        np_=len(c["p0"])
        full=c.get("full_ic",False)
        def unpack(th):
            p=th[:np_]
            if full: y0=th[np_:]   # x1,v1,x2,v2
            else: y0=th[np_:]
            return p,y0
        y0g = [1,0,0,0] if full else list(Y[:,0])
        def r(th):
            p,y0=unpack(th); s=sim(c["typed"],y0,t,p)
            if s is None: return np.full(Y.size,1e3)
            ss=s[[0,2]] if full else s
            return ((ss-Y)/sig[:,None]).ravel()
        best=None
        starts=[np.r_[c["p0"],y0g]]+[np.r_[np.array(c["p0"])*np.exp(rng.normal(0,.5,np_)),y0g] for _ in range(7)]
        for s0 in starts:
            try: f=least_squares(r,s0,x_scale="jac",max_nfev=400)
            except Exception: continue
            if best is None or f.cost<best.cost: best=f
        R=best.fun.reshape(len(sig),n)
        rms=np.sqrt((R**2).mean(axis=1))
        # residual ratio of misfit (noiseless) -> expected R with noise ~ (1+m^2)/(1+d^2)
        msg=" ".join(f"{nm}: misfit RMS/sigma {m:.2f} (held-out ratio vs noise-only ~{np.sqrt(1+m*m):.2f})" for nm,m in zip(c["names"],rms))
        print(k,n,pct,msg, "| fitted",np.round(best.x[:np_],4))
