# Empirically recover the twiddle omega[b] and the m3-flag leak sample,
# using Tier-1 recovered pairs (m1 known exactly from recovered t).
# For each pair: brute-force w in 0..q-1, m3flag=redc_flag(m1*w), find best (w,sample).
import numpy as np, json, time
from _paths import D
q=3329; Rbits=12; Rmod=1<<Rbits
qinv=pow(-pow(q,-1,Rmod),1,Rmod)
U=np.load(D+"U.npy").astype(np.int64); T=np.load(D+"T.npy")
su,iu=np.load(D+"u_fit.npy"); sk,ik=np.load(D+"k1_fit.npy")
def u_loc(idx): return su*idx+iu
def k1_loc(j): return sk*j+ik
def redc_flag(t):
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits; return (u>=q)
def redc_val(t):
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits; return np.where(u>=q,u-q,u)
def nc(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
Tn=nc(T.astype(np.float64))

# bit-reversal-7 Kyber zeta hypothesis
def brv7(x):
    r=0
    for i in range(7): r=(r<<1)|(x&1); x>>=1
    return r
zeta_brv=[pow(17,brv7(k),q) for k in range(128)]

fold=json.load(open(D+"folded_recover.json"))
tier1=[r for r in fold if r['high']][:12]
g=np.arange(q,dtype=np.int64); CH=512

def recover_w(b):
    # m1 known from recovered s_odd (pair b, not b+64)
    sodd=r_lookup[b]['s_odd']; a1=U[:,2*b+1]
    m1=redc_val((sodd*a1).astype(np.int64))
    best=(-1,-1,-1.0)  # w, sample, |corr|
    for lo in range(0,q,CH):
        w=g[lo:lo+CH]
        fl=redc_flag(m1[:,None]*w[None,:]).astype(np.float64)  # N x chunk
        fln=nc(fl)
        C=fln.T@Tn   # chunk x 1500
        ai=np.abs(C)
        idx=np.unravel_index(ai.argmax(), ai.shape)
        v=ai[idx]
        if v>best[2]: best=(int(w[idx[0]]), int(idx[1]), float(C[idx]))
    return best

r_lookup={r['b']:r for r in fold}
t0=time.time(); res=[]
for r in tier1:
    b=r['b']; w,s,c=recover_w(b)
    zb=zeta_brv[b]
    res.append(dict(b=b,w_emp=w,sample=s,corr=round(c,4),zeta_brv=zb,match=bool(w==zb)))
    print(res[-1],"t",round(time.time()-t0,1),flush=True)
json.dump(res,open(D+"calib_m3.json","w"))
print("\nmatches to brv7 zeta table:",sum(x['match'] for x in res),"/",len(res))
print("samples:",sorted(set(x['sample'] for x in res)))
