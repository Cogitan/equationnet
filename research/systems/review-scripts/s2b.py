import platform; platform._wmi_query=lambda *a,**k:(_ for _ in ()).throw(OSError())
import numpy as np
src=open("s2_w.py").read()
src=src.replace("for _ in range(7)]","for _ in range(40)]").replace("np.random.default_rng(0)","np.random.default_rng(1)")
src=src.replace('for k,c in W.items():','for k,c in [(kk,W[kk]) for kk in ("W1","W4")]:').replace("((150,.01),(50,.05))","((150,.01),)")
src=src.replace("rng.normal(0,.5,np_)","rng.normal(0,1.0,np_)")
exec(src)
