# Independent split via Phase-1 flag leaks + sum-to-k0 cross-check.
#   s_even  <- m0_flag  (redc_flag(guess*a0)) at a0's load sample
#   s_odd   <- m1_flag  (redc_flag(guess*a1)) at a1's load sample
# Validator (no ground truth needed): (s_even + s_odd) % q == k0[j]  (k0 already trusted).
import numpy as np, json, time
from _paths import D
q=3329; Rbits=12; Rmod=1<<Rbits
qinv=pow(-pow(q,-1,Rmod),1,Rmod)
U=np.load(D+"U.npy").astype(np.int64); T=np.load(D+"T.npy")
n=T.shape[0]; half=n//2
def norm(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
Tn=norm(T); TnA=norm(T[:half]); TnB=norm(T[half:])
g=np.arange(q,dtype=np.int64)
su,iu=np.load(D+"u_fit.npy")
def u_loc(idx): return su*idx+iu
def redc_flag_mat(operand, sl):   # (N_sl,q) float64, guess*operand
    t=g[None,:]*operand[sl][:,None]
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits
    return (u>=q).astype(np.float64)
def recover(operand, sample, sl, Tnx):
    M=redc_flag_mat(operand, sl); Mn=norm(M)
    rho=Mn.T@Tnx[:,sample]
    b=int(np.abs(rho).argmax()); o=np.argsort(np.abs(rho))[::-1]
    return b, float(rho[b]), float(np.abs(rho[o[0]])-np.abs(rho[o[1]]))
flag=json.load(open(D+"flag_recovery.json"))
DE0=17.5; DE1=-1.0
full=slice(0,n); A=slice(0,half); B=slice(half,n)
res=[]; t0=time.time()
for j in range(128):
    a0=U[:,2*j]; a1=U[:,2*j+1]
    s0=int(round(u_loc(2*j)+DE0)); s1=int(round(u_loc(2*j+1)+DE1))
    se,ce,me=recover(a0,s0,full,Tn)
    so,co,mo=recover(a1,s1,full,Tn)
    seA,_,_=recover(a0,s0,A,TnA); seB,_,_=recover(a0,s0,B,TnB)
    soA,_,_=recover(a1,s1,A,TnA); soB,_,_=recover(a1,s1,B,TnB)
    k0=flag[j]['k0']; kcons=flag[j]['k0_consistent']
    summ=(se+so)%q
    res.append(dict(j=j,k0=k0,kcons=kcons,s0=s0,s1=s1,se=se,so=so,
        ce=ce,co=co,me=me,mo=mo,sum=summ,sum_ok=bool(summ==k0),
        se_sh=bool(se==seA==seB),so_sh=bool(so==soA==soB)))
    if j%16==0: print(j,res[-1],"t",round(time.time()-t0,1),flush=True)
json.dump(res,open(D+"split_crosscheck.json","w"))
conf=[r for r in res if r['kcons']]
print("\n=== j=0 detail (truth se=838 so=2478) ===")
r=res[0]; print(f"se={r['se']}(corr{r['ce']:+.4f}) so={r['so']}(corr{r['co']:+.4f}) sum={r['sum']} k0={r['k0']}")
def frac(rs,key): return f"{sum(x[key] for x in rs)}/{len(rs)}"
print("\n=== sum==k0 (independent m0 & m1 flag routes must agree with trusted k0) ===")
print("all 128      :", frac(res,'sum_ok'))
print("93 k0-confid :", frac(conf,'sum_ok'))
print("\n=== split-half self-consistency ===")
print("se all/conf  :", frac(res,'se_sh'), frac(conf,'se_sh'))
print("so all/conf  :", frac(res,'so_sh'), frac(conf,'so_sh'))
both=[r for r in conf if r['se_sh'] and r['so_sh']]
print("conf & se_sh & so_sh & sum_ok:", sum(r['sum_ok'] for r in both), "/", len(both))
print("corr stats se: median",round(float(np.median([abs(r['ce']) for r in res])),4),
      " so: median",round(float(np.median([abs(r['co']) for r in res])),4))
print("DONE",round(time.time()-t0,1))
