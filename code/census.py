# Systematic split-leak census at j=0 (known truth), the experiment prior work lacked.
# For each candidate leakage model (a deterministic fn of the single unknown t=s[2j],
# with s[2j+1]=(k0-t)%q fixed), scan all 1500 samples and report where the TRUE t ranks
# best among all 3329 candidates. If >=2 independent models rank true-t highly at
# distinct samples, a combined distinguisher is justified.
import numpy as np, time
from _paths import D
q=3329; Rbits=12; Rmod=1<<Rbits
qinv=pow(-pow(q,-1,Rmod),1,Rmod)
U=np.load(D+"U.npy").astype(np.int64); T=np.load(D+"T.npy")
n=T.shape[0]
def norm(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
Tn=norm(T)
g=np.arange(q,dtype=np.int64)
def redc_val(t):
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits; return np.where(u>=q,u-q,u)
def redc_flag(t):
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits; return (u>=q)

# Kyber twiddles (one convention); j=0 -> zeta per m3_test = zetas[0]=1
def brv7(x):
    r=0
    for i in range(7): r=(r<<1)|(x&1); x>>=1
    return r
zetas=[pow(17,brv7(k),q) for k in range(128)]

j=0; k0_true=3316; t_true=838
a0=U[:,2*j]; a1=U[:,2*j+1]
k1v=(a0+a1)%q
zeta=zetas[j]  # =1 at j=0 (degenerate per prior note) -- still non-constant flag
m2_const=redc_val(k0_true*k1v)  # independent of t once k0 known

# Build model matrix (N,q) for a given model name, chunked over guesses to bound memory.
def build_rho(modelname, chunk=256):
    rho=np.zeros((q,1500),dtype=np.float32)
    for lo in range(0,q,chunk):
        hi=min(q,lo+chunk); gc=g[lo:hi]  # candidate t values
        t=gc; sodd=(k0_true-t)%q
        m0=redc_val(t[None,:]*a0[:,None])          # (N,c)
        m1=redc_val(sodd[None,:]*a1[:,None])        # (N,c)
        if modelname=="k2_flag":
            Mv=((m0+m1)>=q)
        elif modelname=="k2_val":
            Mv=(m0+m1)%q
        elif modelname=="out1_flag":    # tmp=m2-k2 <0 ?
            k2=(m0+m1)%q; Mv=(m2_const[:,None]<k2)
        elif modelname=="out1_val":
            k2=(m0+m1)%q; Mv=(m2_const[:,None]-k2)%q
        elif modelname=="m0_flag":
            Mv=redc_flag(t[None,:]*a0[:,None])
        elif modelname=="m1_flag":
            Mv=redc_flag(sodd[None,:]*a1[:,None])
        elif modelname=="m3_flag":
            m3t=m1*zeta; Mv=redc_flag(m3t)
        elif modelname=="out0_flag":
            m3=redc_val(m1*zeta); Mv=((m0+m3)>=q)
        elif modelname=="out0_val":
            m3=redc_val(m1*zeta); Mv=(m0+m3)%q
        else: raise ValueError(modelname)
        Mn=norm(Mv.astype(np.float64))
        rho[lo:hi]=(Mn.T@Tn).astype(np.float32)
    return rho

models=["k2_flag","k2_val","out1_flag","out1_val","m0_flag","m1_flag","m3_flag","out0_flag","out0_val"]
print(f"j={j} k0={k0_true} t_true={t_true} zeta={zeta}")
print(f"noise-floor ref: 1/sqrt(N)={1/np.sqrt(n):.4f}; max-of-{q} approx={np.sqrt(2*np.log(q))/np.sqrt(n):.4f}")
for mn in models:
    t0=time.time()
    rho=build_rho(mn)
    ar=np.abs(rho)
    rank=(ar>ar[t_true][None,:]).sum(0)   # rank of true t at each sample (0=best)
    order=np.argsort(rank)[:4]
    info=" | ".join(f"s={s} rank={int(rank[s])} corr={rho[t_true,s]:+.4f} max={ar[:,s].max():.4f}" for s in order)
    print(f"{mn:10s} [{time.time()-t0:4.1f}s] {info}", flush=True)
