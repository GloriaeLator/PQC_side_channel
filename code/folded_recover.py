# Folded recovery exploiting s[i]==s[i+128] (period-128 secret).
# For each base pair b in 0..63, combine evidence from pair b AND pair b+64 (same traces,
# different sample columns, INDEPENDENT public inputs) -> double SNR.
#   k0_b : fold m2-flag over {b, b+64}
#   split: fold {m1(odd),m0(even),k2} leak points over {b, b+64}; 1-unknown t=s_even.
# Confidence: split-half (full==A==B) on the folded score.
import numpy as np, json, time
from _paths import D
q=3329; Rbits=12; Rmod=1<<Rbits
qinv=pow(-pow(q,-1,Rmod),1,Rmod)
U=np.load(D+"U.npy").astype(np.int64); T=np.load(D+"T.npy")
n=T.shape[0]; half=n//2
su,iu=np.load(D+"u_fit.npy"); sk,ik=np.load(D+"k1_fit.npy")
def u_loc(idx): return su*idx+iu
def k1_loc(j): return sk*j+ik
g=np.arange(q,dtype=np.int64)
def nc(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
rows={'F':slice(0,n),'A':slice(0,half),'B':slice(half,n)}
Tn={k:nc(T[s]) for k,s in rows.items()}
def redc(t):
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits; flg=(u>=q); return flg,np.where(flg,u-q,u)
CH=512
def clamp(s): return 0<=s<1500

def fold_k0(b):
    score={k:np.zeros(q) for k in rows}
    pts=[(j,int(round(k1_loc(j)+1))) for j in (b,b+64)]
    pts=[(j,s) for (j,s) in pts if clamp(s)]
    for lo in range(0,q,CH):
        c=g[lo:lo+CH]
        acc={k:np.zeros(len(c)) for k in rows}
        for (j,s) in pts:
            k1v=(U[:,2*j]+U[:,2*j+1])%q
            fl,_=redc(c[None,:]*k1v[:,None])
            fl=fl.astype(np.float64)
            for k in rows:
                Mn=nc(fl[rows[k]]); acc[k]+=(Mn.T@Tn[k][:,s])**2
        for k in rows: score[k][lo:lo+len(c)]=acc[k]
    return {k:int(v.argmax()) for k,v in score.items()}, score['F']

def fold_split(b,k0):
    score={k:np.zeros(q) for k in rows}
    plan=[]
    for j in (b,b+64):
        base=int(round(u_loc(2*j+1)))
        for d in (-1,0,1):
            if clamp(base+d): plan.append((j,'m1',base+d))
        s0=int(round(u_loc(2*j)+17.5))
        if clamp(s0): plan.append((j,'m0',s0))
        sk2=int(round(k1_loc(j)-16))
        if clamp(sk2): plan.append((j,'k2',sk2))
    for lo in range(0,q,CH):
        t=g[lo:lo+CH]; acc={k:np.zeros(len(t)) for k in rows}
        cache={}
        for j in (b,b+64):
            a0=U[:,2*j]; a1=U[:,2*j+1]; sodd=(k0-t)%q
            f0,v0=redc(t[None,:]*a0[:,None]); f1,v1=redc(sodd[None,:]*a1[:,None])
            k2f=((v0+v1)>=q)
            cache[(j,'m0')]=f0.astype(np.float64); cache[(j,'m1')]=f1.astype(np.float64)
            cache[(j,'k2')]=k2f.astype(np.float64)
        for (j,tag,s) in plan:
            M=cache[(j,tag)]
            for k in rows:
                Mn=nc(M[rows[k]]); acc[k]+=(Mn.T@Tn[k][:,s])**2
        for k in rows: score[k][lo:lo+len(t)]=acc[k]
    res={k:int(v.argmax()) for k,v in score.items()}
    o=np.argsort(score['F'])[::-1]; margin=float(score['F'][o[0]]-score['F'][o[1]])
    return res, margin

out=[]; t0=time.time()
for b in range(64):
    kk,_=fold_k0(b); k0=kk['F']; k0_sh=(kk['F']==kk['A']==kk['B'])
    ss,margin=fold_split(b,k0); t=ss['F']; sp_sh=(ss['F']==ss['A']==ss['B'])
    out.append(dict(b=b,k0=k0,k0_sh=bool(k0_sh),s_even=t,s_odd=(k0-t)%q,
                    split_sh=bool(sp_sh),margin=margin,high=bool(k0_sh and sp_sh)))
    if b%8==0: print(b,out[-1],"t",round(time.time()-t0,1),flush=True)
json.dump(out,open(D+"folded_recover.json","w"))
r0=out[0]
print("\nb=0: s_even=%d(truth838) s_odd=%d(truth2478) high=%s"%(r0['s_even'],r0['s_odd'],r0['high']))
nh=sum(r['high'] for r in out)
print("folded high-conf base pairs: %d/64 => %d h-coeffs => %d/256 s-coeffs"%(nh,2*nh,4*nh))
print("k0_sh:",sum(r['k0_sh'] for r in out),"/64  split_sh:",sum(r['split_sh'] for r in out),"/64")
print("DONE",round(time.time()-t0,1))
