# Last k0 channel for the 8 weak pairs: m2-VALUE Hamming-weight model (not the flag).
# m2=Mont(k0,k1)=redc_val(k0*k1). CPA with HW(m2) over a window near k1_loc(b).
import numpy as np, json, time
from _paths import D
q=3329; Rbits=12; Rmod=1<<Rbits
qinv=pow(-pow(q,-1,Rmod),1,Rmod)
U=np.load(D+"U.npy").astype(np.int64); T=np.load(D+"T.npy")
n=T.shape[0]; half=n//2
sk,ik=np.load(D+"k1_fit.npy")
def k1_loc(j): return sk*j+ik
def redc_val(t):
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits; return np.where(u>=q,u-q,u)
HWT=np.array([bin(x).count("1") for x in range(q)],dtype=np.float64)
def hw(a): return HWT[a]
def nc(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
rows={'F':slice(0,n),'A':slice(0,half),'B':slice(half,n)}
Tn={k:nc(T[s].astype(np.float64)) for k,s in rows.items()}
g=np.arange(q,dtype=np.int64); CH=512
def clamp(s): return 0<=s<1500
WIN=range(-4,8)
def fold_k0_hw(b):
    score={k:np.zeros(q) for k in rows}
    pts=[]
    for j in (b,b+64):
        for d in WIN:
            s=int(round(k1_loc(j)+d))
            if clamp(s): pts.append((j,s))
    for lo in range(0,q,CH):
        c=g[lo:lo+CH]; acc={k:np.zeros(len(c)) for k in rows}; cache={}
        for j in (b,b+64):
            k1v=(U[:,2*j]+U[:,2*j+1])%q
            m2=redc_val(c[None,:]*k1v[:,None])   # N x chunk
            cache[j]=hw(m2)
        for (j,s) in pts:
            Mn_all=cache[j]
            for k in rows:
                Mn=nc(Mn_all[rows[k]]); acc[k]+=(Mn.T@Tn[k][:,s])**2
        for k in rows: score[k][lo:lo+len(c)]=acc[k]
    res={k:int(v.argmax()) for k,v in score.items()}
    o=np.argsort(score['F'])[::-1]; margin=float(score['F'][o[0]]-score['F'][o[1]])
    return res,margin
fold=json.load(open(D+"folded_recover.json"))
bad=[r['b'] for r in fold if not r['k0_sh']]
old={r['b']:r['k0'] for r in fold}
t0=time.time(); out=[]
for b in bad:
    res,margin=fold_k0_hw(b); sh=(res['F']==res['A']==res['B'])
    out.append(dict(b=b,k0_old=old[b],k0_new=res['F'],A=res['A'],B=res['B'],k0_sh=bool(sh),margin=round(margin,5)))
    print(out[-1],"t",round(time.time()-t0,1),flush=True)
json.dump(out,open(D+"k0_hw.json","w"))
print("\nHW now split-half stable:",sum(x['k0_sh'] for x in out),"/",len(out))
