# Profiled (template) attack on the 13 stuck pairs.
# TRAIN on high-confidence pairs (known intermediates): per-event, per-value mean-power
# template L[sample][value], plus per-sample training R2 as an SNR weight.
# ATTACK: score each candidate by SUM_s w_s * corr(L-predicted, observed)^2, over events
# and folded over {b, b+64}; split-half (A/B) consistency as validator.
import numpy as np, json, time, sys
from _paths import D
q=3329; Rbits=12; Rmod=1<<Rbits
qinv=pow(-pow(q,-1,Rmod),1,Rmod)
U=np.load(D+"U.npy").astype(np.int64); T=np.load(D+"T.npy").astype(np.float64)
n=T.shape[0]; half=n//2
su,iu=np.load(D+"u_fit.npy"); sk,ik=np.load(D+"k1_fit.npy")
def u_loc(idx): return su*idx+iu
def k1_loc(j): return sk*j+ik
def redc_val(t):
    m=(t*qinv)%Rmod; u=(t+m*q)>>Rbits; return np.where(u>=q,u-q,u)
def clamp(s): return 0<=s<1500

OFF=np.arange(-3,5)  # local window offsets
# event -> (center_fn(j), value_fn) ; value_fn(j, se, so, k0) -> per-trace value array
def ev_center(ev,j):
    if ev=='m1': return u_loc(2*j+1)
    if ev=='m0': return u_loc(2*j)+17.5
    if ev=='k2': return k1_loc(j)-16
    if ev=='m2': return k1_loc(j)+1
def ev_samples(ev,j):
    c=int(round(ev_center(ev,j)))
    return [c+int(o) for o in OFF if clamp(c+int(o))]
def ev_value(ev,j,se,so,k0):
    a0=U[:,2*j]; a1=U[:,2*j+1]
    if ev=='m1': return redc_val(so*a1)
    if ev=='m0': return redc_val(se*a0)
    if ev=='k2': return (redc_val(se*a0)+redc_val(so*a1))%q
    if ev=='m2': return redc_val(k0*((a0+a1)%q))

fold=json.load(open(D+"folded_recover.json"))
train=[r for r in fold if r['high']]           # 51 high-conf base pairs
targets=[r for r in fold if not r['high']]      # the 13
print("train pairs:",len(train)," targets:",len(targets),flush=True)

# ---- BUILD TEMPLATES ----
# For split templates (m1,m0,k2): value depends on known se/so. For k0 template (m2): on k0.
EVENTS_SPLIT=['m1','m0','k2']; EVENTS_K0=['m2']
def build_template(ev):
    # pooled per-value sums at a CANONICAL local window (index by offset position)
    nw=len(OFF)
    S=np.zeros((nw,q)); C=np.zeros((nw,q)); SS=np.zeros((nw,q)); tot_s=np.zeros(nw); tot_ss=np.zeros(nw); tot_n=0
    for r in train:
        b=r['b']; se=r['s_even']; so=r['s_odd']; k0=r['k0']
        for j in (b,b+64):
            c=int(round(ev_center(ev,j)))
            cols=[c+int(o) for o in OFF]
            ok=[i for i,o in enumerate(OFF) if clamp(c+int(o))]
            if len(ok)<nw: continue  # skip edge iterations (rare)
            val=ev_value(ev,j,se,so,k0)
            O=T[:,cols]  # n x nw
            for i in range(nw):
                w=O[:,i]
                S[i]+=np.bincount(val,weights=w,minlength=q)
                SS[i]+=np.bincount(val,weights=w*w,minlength=q)
                C[i]+=np.bincount(val,minlength=q)
            tot_s+=O.sum(0); tot_ss+=(O*O).sum(0); tot_n+=n
    L=np.where(C>0,S/np.maximum(C,1),0.0)          # per-value mean power
    # training R2 per offset: 1 - E[resid^2]/Var(O)
    # SS_resid = sum(w^2) - sum(mean^2 * count) ; Var(O)=tot_ss/tot_n - (tot_s/tot_n)^2
    ss_within=SS.sum(1)-( (S*S)/np.maximum(C,1) ).sum(1)
    var_tot=tot_ss - tot_s*tot_s/tot_n
    R2=np.clip(1.0-ss_within/np.maximum(var_tot,1e-9),0,1)
    return L,R2
t0=time.time()
TMPL={}
for ev in EVENTS_SPLIT+EVENTS_K0:
    TMPL[ev]=build_template(ev)
    print("template",ev,"R2 per offset:",np.round(TMPL[ev][1],4),"t",round(time.time()-t0,1),flush=True)

rows={'F':slice(0,n),'A':slice(0,half),'B':slice(half,n)}
def c_center(x):
    return x-x.mean(0)
# precompute centered observed is per-sample; do on the fly
g=np.arange(q,dtype=np.int64); CH=256

def score_candidates(evs, jlist, val_of):
    # val_of(ev,j,cand_array_broadcast) not convenient; we loop candidates in chunks.
    score={k:np.zeros(q) for k in rows}
    for lo in range(0,q,CH):
        cand=g[lo:lo+CH]; acc={k:np.zeros(len(cand)) for k in rows}
        for ev in evs:
            L,R2=TMPL[ev]
            for j in jlist:
                c=int(round(ev_center(ev,j)))
                for i,o in enumerate(OFF):
                    s=c+int(o)
                    if not clamp(s) or R2[i]<=0: continue
                    O=T[:,s]
                    vals=val_of(ev,j,cand)          # n x len(cand) int
                    Pred=L[i][vals]                  # n x len(cand) predicted power
                    for k in rows:
                        sl=rows[k]
                        P=Pred[sl]; Ok=O[sl]
                        Pc=P-P.mean(0); Oc=Ok-Ok.mean()
                        num=Oc@Pc
                        den=np.sqrt((Pc*Pc).sum(0))*np.sqrt((Oc*Oc).sum())
                        rho=np.where(den>0,num/den,0.0)
                        acc[k]+=R2[i]*rho*rho
        for k in rows: score[k][lo:lo+len(cand)]=acc[k]
    res={k:int(v.argmax()) for k,v in score.items()}
    o=np.argsort(score['F'])[::-1]; margin=float(score['F'][o[0]]-score['F'][o[1]])
    return res,margin

def split_valof(ev,j,cand,k0):
    a0=U[:,2*j][:,None]; a1=U[:,2*j+1][:,None]; t=cand[None,:]; so=(k0-t)%q
    if ev=='m1': return redc_val(so*a1)
    if ev=='m0': return redc_val(t*a0)
    if ev=='k2': return (redc_val(t*a0)+redc_val(so*a1))%q
def k0_valof(ev,j,cand):
    k1=((U[:,2*j]+U[:,2*j+1])%q)[:,None]; c=cand[None,:]
    return redc_val(c*k1)

out=[]
for r in targets:
    b=r['b']; t1=time.time()
    rec=dict(b=b)
    if r['k0_sh']:   # k0 trusted: 1-unknown split
        k0=r['k0']; rec['mode']='split'; rec['k0']=k0
        res,margin=score_candidates(EVENTS_SPLIT,(b,b+64),lambda ev,j,c:split_valof(ev,j,c,k0))
        t=res['F']; rec.update(s_even=t,s_odd=(k0-t)%q,A=res['A'],B=res['B'],
                                split_sh=bool(res['F']==res['A']==res['B']),margin=round(margin,5))
        rec['high']=rec['split_sh']
    else:            # recover k0 first, then split
        rec['mode']='k0+split'
        kres,kmargin=score_candidates(EVENTS_K0,(b,b+64),k0_valof)
        k0=kres['F']; k0_sh=bool(kres['F']==kres['A']==kres['B'])
        rec.update(k0=k0,k0_A=kres['A'],k0_B=kres['B'],k0_sh=k0_sh,k0_margin=round(kmargin,5))
        res,margin=score_candidates(EVENTS_SPLIT,(b,b+64),lambda ev,j,c:split_valof(ev,j,c,k0))
        t=res['F']; sp_sh=bool(res['F']==res['A']==res['B'])
        rec.update(s_even=t,s_odd=(k0-t)%q,A=res['A'],B=res['B'],split_sh=sp_sh,margin=round(margin,5))
        rec['high']=bool(k0_sh and sp_sh)
    out.append(rec); print(rec,"t",round(time.time()-t1,1),flush=True)
json.dump(out,open(D+"template_attack.json","w"))
# sanity: also run on pair 0 (ground truth) as a positive control
ctrl=[r for r in train if r['b']==0][0]
res,margin=score_candidates(EVENTS_SPLIT,(0,64),lambda ev,j,c:split_valof(ev,j,c,ctrl['k0']))
print("\nCONTROL b=0: s_even=%d (truth 838) sh=%s margin=%.5f"%(res['F'],res['F']==res['A']==res['B'],margin))
newhigh=[r['b'] for r in out if r['high']]
print("newly high-confidence among the 13:",newhigh,"=>",len(newhigh),"pairs")
print("DONE",round(time.time()-time.time(),1))
