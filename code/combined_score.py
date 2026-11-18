# Combined multi-checkpoint distinguisher for the pair split.
# Once k0[j] known, pair is 1-unknown t=s_even (s_odd=(k0-t)%q). Score each candidate
# by SUM of squared correlations across all its leak points: m1(odd) at load window,
# m0(even), k2 pre-reduction flag. Validate argmax against j=0 ground truth, then
# split-half (full==A==B) as confidence filter.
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
def norm_cols(x):
    x=x-x.mean(0); nn=np.linalg.norm(x,axis=0); nn[nn==0]=1; return x/nn
flag=json.load(open(D+"flag_recovery.json"))
conf_js=[r['j'] for r in flag if r['k0_consistent']]
rowsets={'F':slice(0,n),'A':slice(0,half),'B':slice(half,n)}
# precompute normalized trace columns lazily per sample per rowset
def redc(t):
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits
    flg=(u>=q); val=np.where(flg,u-q,u); return flg,val

def score_pair(j, rows, Tn_rows):
    a0=U[rows,2*j]; a1=U[rows,2*j+1]; k0=flag[j]['k0']
    N=a0.shape[0]
    sm1=[int(round(u_loc(2*j+1)))-1,int(round(u_loc(2*j+1))),int(round(u_loc(2*j+1)))+1]
    sm0=int(round(u_loc(2*j)+17.5)); sk2=int(round(k1_loc(j)-16))
    samples=sm1+[sm0,sk2]
    samples=[s for s in samples if 0<=s<1500]
    Tcols=Tn_rows[:,samples]          # (N, S)
    score=np.zeros(q)
    # which model applies to which sample index
    # build per candidate chunk
    CH=512
    # model tags: first len(sm1) -> m1 (odd), then m0 (even), then k2
    tags=['m1']*len([s for s in sm1 if 0<=s<1500])+['m0','k2'][:0]  # placeholder
    # rebuild tags aligned with filtered 'samples'
    raw=[('m1',s) for s in sm1]+[('m0',sm0),('k2',sk2)]
    raw=[(t,s) for (t,s) in raw if 0<=s<1500]
    tags=[t for (t,s) in raw]
    for lo in range(0,q,CH):
        hi=min(q,lo+CH); t=g[lo:hi]; sodd=(k0-t)%q
        f0,v0=redc(t[None,:]*a0[:,None])     # even product (N,c)
        f1,v1=redc(sodd[None,:]*a1[:,None])  # odd product
        k2f=((v0+v1)>=q)
        Mall={'m1':f1.astype(np.float64),'m0':f0.astype(np.float64),'k2':k2f.astype(np.float64)}
        contrib=np.zeros((hi-lo,))
        for si,(tag) in enumerate(tags):
            Mn=norm_cols(Mall[tag])
            rho=Mn.T@Tcols[:,si]
            contrib=contrib+rho**2
        score[lo:hi]=contrib
    return score, k0

out=[]; t0=time.time()
Tn_full=norm_cols(T); Tn_A=norm_cols(T[:half]); Tn_B=norm_cols(T[half:])
Tns={'F':Tn_full,'A':Tn_A,'B':Tn_B}
for j in conf_js:
    sF,k0=score_pair(j,rowsets['F'],Tns['F']); tF=int(sF.argmax())
    sA,_=score_pair(j,rowsets['A'],Tns['A']); tA=int(sA.argmax())
    sB,_=score_pair(j,rowsets['B'],Tns['B']); tB=int(sB.argmax())
    o=np.argsort(sF)[::-1]; margin=float(sF[o[0]]-sF[o[1]])
    hi=(tF==tA==tB)
    out.append(dict(j=j,k0=k0,t=tF,s_even=tF,s_odd=(k0-tF)%q,margin=margin,high=bool(hi)))
    if j%24==0: print(j,out[-1],"t",round(time.time()-t0,1),flush=True)
json.dump(out,open(D+"combined_score.json","w"))
r0=[r for r in out if r['j']==0][0]
print("\nj=0: s_even=%d (truth 838) s_odd=%d (truth 2478) high=%s"%(r0['s_even'],r0['s_odd'],r0['high']))
nh=sum(r['high'] for r in out)
print("split-half consistent (combined): %d/%d pairs => %d coeffs"%(nh,len(out),2*nh))
print("high-conf js:",[r['j'] for r in out if r['high']])
print("DONE",round(time.time()-t0,1))
