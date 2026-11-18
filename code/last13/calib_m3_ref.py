# Now that the PDF confirms omega = Kyber reference twiddle table, test which FORM
# of the table the hardware used, by checking whether m3's correction flag leaks
# on Tier-1 pairs (where m1 is known exactly). Directed: known omega[j], scan sample.
import numpy as np, json, time
from _paths import D
q=3329; Rbits=12; Rmod=1<<Rbits
qinv=pow(-pow(q,-1,Rmod),1,Rmod)
U=np.load(D+"U.npy").astype(np.int64); T=np.load(D+"T.npy").astype(np.float64)
sk,ik=np.load(D+"k1_fit.npy"); su,iu=np.load(D+"u_fit.npy")
def k1_loc(j): return sk*j+ik
def redc_flag(t):
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits; return (u>=q)
def redc_val(t):
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits; return np.where(u>=q,u-q,u)
def nc(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
Tn=nc(T)

def brv7(x):
    r=0
    for i in range(7): r=(r<<1)|(x&1); x>>=1
    return r
raw=np.array([pow(17,brv7(k),q) for k in range(128)],dtype=np.int64)      # 17^brv(k)
R16=(1<<16)%q; R12=(1<<12)%q
tables={
 "raw_17^brv":            raw,
 "mont16 (raw*2^16)":     (raw*R16)%q,
 "mont12 (raw*2^12)":     (raw*R12)%q,
 "raw*Rinv (raw*R^-1)":   (raw*pow(R12,-1,q))%q,
 "pow17_k (no brv)":      np.array([pow(17,k,q) for k in range(128)],dtype=np.int64),
}
# noise floor for a 1500-sample max ~ sqrt(2 ln 1500)/sqrt(N)
floor=np.sqrt(2*np.log(1500))/np.sqrt(T.shape[0])
print("sample-max noise floor ~=",round(float(floor),4),flush=True)

fold=json.load(open(D+"folded_recover.json"))
tier1=[r for r in fold if r['high']]            # 51 high-confidence pairs
# use pairs with omega != 1 (j != 0) and spread out
test_pairs=[r for r in tier1 if r['b']!=0][:16]

def m3flag_known(j, sodd, omega):
    a1=U[:,2*j+1]; m1=redc_val((sodd*a1))
    return redc_flag(m1*omega)

t0=time.time()
for name,tab in tables.items():
    hits=0; samples=[]; rhos=[]
    for r in test_pairs:
        b=r['b']; sodd=r['s_odd']
        for j in (b,b+64):                       # period twins, both known
            om=int(tab[j]) if j<128 else int(tab[j-128])
            fl=m3flag_known(j if j<128 else j, sodd, om).astype(np.float64)
            # m1/m3 live in phase 2/3; scan a broad window after the m1 load
            v=nc(fl[:,None]); rho=(v.T@Tn)[0]
            s=int(np.abs(rho).argmax()); c=float(rho[s])
            if abs(c)>1.5*floor: hits+=1; samples.append(s); rhos.append(round(c,4))
    print(f"{name:22s} leaks>1.5xfloor: {hits}/{2*len(test_pairs)}  "
          f"samples={sorted(set(samples))[:12]} rhos={sorted(rhos,key=abs)[-6:]}",flush=True)
print("done",round(time.time()-t0,1))
