# Widened split for k0-good/split-bad pairs: wider windows on m1(odd)/m0(even)/k2,
# plus the Phase-3 borrow flag tmp=m2-k2<0 (t-sensitive via k2). k0 trusted.
import numpy as np, json, time, sys
from _paths import D
q=3329; Rbits=12; Rmod=1<<Rbits
qinv=pow(-pow(q,-1,Rmod),1,Rmod)
U=np.load(D+"U.npy").astype(np.int64); T=np.load(D+"T.npy")
n=T.shape[0]; half=n//2
su,iu=np.load(D+"u_fit.npy"); sk,ik=np.load(D+"k1_fit.npy")
def u_loc(idx): return su*idx+iu
def k1_loc(j): return sk*j+ik
def redc(t):
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits; return (u>=q),np.where(u>=q,u-q,u)
def nc(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
rows={'F':slice(0,n),'A':slice(0,half),'B':slice(half,n)}
Tn={k:nc(T[s].astype(np.float64)) for k,s in rows.items()}
g=np.arange(q,dtype=np.int64); CH=512
def clamp(s): return 0<=s<1500

def fold_split_wide(b,k0):
    score={k:np.zeros(q) for k in rows}
    plan=[]
    for j in (b,b+64):
        for d in (-2,-1,0,1,2):
            s=int(round(u_loc(2*j+1))+d)
            if clamp(s): plan.append((j,'m1',s))
        for d in (-1,0,1):
            s=int(round(u_loc(2*j)+17.5)+d)
            if clamp(s): plan.append((j,'m0',s))
        for d in range(-18,-12):
            s=int(round(k1_loc(j))+d)
            if clamp(s): plan.append((j,'k2',s))
        # Phase-3 borrow flag region (OUT[i+1]) ~ after combine
        for d in range(2,10):
            s=int(round(k1_loc(j))+d)
            if clamp(s): plan.append((j,'bor',s))
    for lo in range(0,q,CH):
        t=g[lo:lo+CH]; acc={k:np.zeros(len(t)) for k in rows}; cache={}
        for j in (b,b+64):
            a0=U[:,2*j]; a1=U[:,2*j+1]; sodd=(k0-t)%q
            f0,v0=redc(t[None,:]*a0[:,None]); f1,v1=redc(sodd[None,:]*a1[:,None])
            k1v=(a0+a1)%q
            _,m2=redc((k0*k1v)[:,None]*np.ones(len(t),dtype=np.int64)[None,:])
            k2=(v0+v1)%q
            bor=(m2<k2)  # tmp=m2-k2 < 0
            cache[(j,'m0')]=f0.astype(np.float64); cache[(j,'m1')]=f1.astype(np.float64)
            cache[(j,'k2')]=((v0+v1)>=q).astype(np.float64); cache[(j,'bor')]=bor.astype(np.float64)
        for (j,tag,s) in plan:
            M=cache[(j,tag)]
            for k in rows:
                Mn=nc(M[rows[k]]); acc[k]+=(Mn.T@Tn[k][:,s])**2
        for k in rows: score[k][lo:lo+len(t)]=acc[k]
    res={k:int(v.argmax()) for k,v in score.items()}
    o=np.argsort(score['F'])[::-1]; margin=float(score['F'][o[0]]-score['F'][o[1]])
    return res,margin

fold=json.load(open(D+"folded_recover.json"))
# targets: k0 good but split bad
targets=[r for r in fold if r['k0_sh'] and not r['split_sh']]
print("targets (k0-good/split-bad):",[r['b'] for r in targets])
t0=time.time(); out=[]
for r in targets:
    b=r['b']; k0=r['k0']
    res,margin=fold_split_wide(b,k0)
    sh=(res['F']==res['A']==res['B'])
    out.append(dict(b=b,k0=k0,t_old=r['s_even'],t_new=res['F'],
                    s_even=res['F'],s_odd=(k0-res['F'])%q,A=res['A'],B=res['B'],
                    split_sh=bool(sh),margin=round(margin,5)))
    print(out[-1],"t",round(time.time()-t0,1),flush=True)
json.dump(out,open(D+"split_wide.json","w"))
print("\nnow split-half stable:",sum(x['split_sh'] for x in out),"/",len(out))
