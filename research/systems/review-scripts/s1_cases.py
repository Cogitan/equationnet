import platform; platform._wmi_query=lambda *a,**k:(_ for _ in ()).throw(OSError())
import numpy as np
from scipy.integrate import solve_ivp
from math import comb

def lv(t,y,a=1.0,b=0.1,c=0.075,d=1.5): R,F=y; return [a*R-b*R*F, c*R*F-d*F]
def sir(t,y,beta=0.5,gamma=0.1,N=1000): S,I,R=y; return [-beta*S*I/N, beta*S*I/N-gamma*I, gamma*I]
def osc(t,y,c=0.1,k=1.0,g=0.2): x1,v1,x2,v2=y; return [v1,-c*v1-k*x1-g*(x1-x2),v2,-c*v2-k*x2-g*(x2-x1)]
def ch(t,y,k1=0.5,k2=0.15): A,B=y; return [-k1*A,k1*A-k2*B]
def fhn(t,y,I0=0.5,e=0.08,a=0.7,b=0.8): v,w=y; return [v-v**3/3-w+I0, e*(v+a-b*w)]
cases={"S1":(lv,[10,5],15,[0,1],["R","F"]),"S2":(sir,[995,5,0],60,[0,1,2],["S","I","Rc"]),
 "S3":(osc,[1,0,0,0],40,[0,2],["x1","x2"]),"S4":(ch,[10,0],30,[0,1],["A","B"]),"S5":(fhn,[-1,1],100,[0,1],["v","w"])}
def d4(y):
    w=np.array([(-1)**j*comb(4,j) for j in range(5)],float); w/=np.sqrt((w**2).sum())
    e=np.convolve(y,w,mode="valid"); return np.sqrt(np.mean(e**2))
for k,(f,y0,T,cols,names) in cases.items():
    for n,pct in ((150,.01),(50,.05)):
        t=np.linspace(0,T,n)
        s=solve_ivp(f,(0,T),y0,t_eval=t,rtol=1e-10,atol=1e-10,method="LSODA")
        Y=s.y[cols]
        out=[]
        for j,nm in enumerate(names):
            y=Y[j]; rng_=np.ptp(y); sig=pct*rng_
            nf=int(round(.2*n)); tail=y[-nf:]
            # signal-only diff4 (bias) relative to sigma; and with noise
            bias=d4(y)/sig
            out.append(f"{nm}: min {y.min():.3g} max {y.max():.3g} sig {sig:.3g} | tail(last20%) ptp/sig {np.ptp(tail)/sig:.2f} | diff4(signal)/sig {bias:.2f} -> est/true ~{np.sqrt(1+bias**2):.2f}")
        print(k,n,pct,"\n   "+"\n   ".join(out))
# extra: S2 peak time, S5 period
t=np.linspace(0,60,6001); s=solve_ivp(sir,(0,60),[995,5,0],t_eval=t,rtol=1e-10,atol=1e-8)
print("SIR peak I", s.y[1].max(), "at t", t[s.y[1].argmax()], "S(60)",s.y[0,-1], "I at t=45", s.y[1][4500])
t=np.linspace(0,100,10001); s=solve_ivp(fhn,(0,100),[-1,1],t_eval=t,rtol=1e-10,atol=1e-10)
v=s.y[0]; up=np.where((v[:-1]<0)&(v[1:]>=0))[0]; print("FHN upward zero crossings at t", t[up], "periods", np.diff(t[up]))
dv=np.abs(np.gradient(v,t)); print("FHN max |v'|",dv.max(), " time with |v'|>0.5:", (dv>0.5).mean()*100,"%")
