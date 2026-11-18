# Thorough: test m3-VALUE and OUT[i]=(m0+m3) value + carry flag across omega tables.
import numpy as np, json
from _paths import D
q=3329; Rbits=12; Rmod=1<<Rbits; qinv=pow(-pow(q,-1,Rmod),1,Rmod)
U=np.load(D+"U.npy").astype(np.int64); T=np.load(D+"T.npy").astype(np.float64)
def redc_val(t):
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits; return np.where(u>=q,u-q,u)
def nc(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
Tn=nc(T); HW=np.array([bin(x).count("1") for x in range(q)])
def brv7(x):
    r=0
    for i in range(7): r=(r<<1)|(x&1); x>>=1
    return r
raw=np.array([pow(17,brv7(k),q) for k in range(128)],dtype=np.int64)
R12=(1<<12)%q; R16=(1<<16)%q
tabs={"raw":raw,"mont12":(raw*R12)%q,"mont16":(raw*R16)%q}
floor=np.sqrt(2*np.log(1500))/np.sqrt(T.shape[0])
fold=json.load(open(D+"folded_recover.json"))
tier1=[r for r in fold if r['high'] and r['b']!=0][:16]
def corr_best(vec):
    v=nc(vec.astype(np.float64)[:,None]); rho=(v.T@Tn)[0]
    s=int(np.abs(rho).argmax()); return s,float(rho[s])
for name,tab in tabs.items():
    for model in ("m3_val_HW","out0_val_HW","out0_carry"):
        hits=0; best=[]
        for r in tier1:
            b=r['b']; se=r['s_even']; so=r['s_odd']
            for j in (b,b+64):
                a0=U[:,2*j]; a1=U[:,2*j+1]
                m1=redc_val(so*a1); m0=redc_val(se*a0); m3=redc_val(m1*int(tab[j]))
                if model=="m3_val_HW": vec=HW[m3]
                elif model=="out0_val_HW": vec=HW[(m0+m3)%q]
                else: vec=((m0+m3)>=q).astype(np.int64)
                s,c=corr_best(vec)
                if abs(c)>1.5*floor: hits+=1; best.append(round(c,4))
        print(f"{name:7s} {model:12s} leaks>1.5xfloor: {hits:2d}/32  top={sorted(best,key=abs)[-4:]}")
