import numpy as np, json
from scipy import stats
a=np.load('arr5.npz'); T=a['T'][:,:3]; N=a['N']; Wt=a['Wt']; n,k=T.shape
levels=(0,50,100,150); rng=np.random.default_rng(7)
cells=[np.where((N==l)&(Wt==w))[0] for l in levels for w in (1,0)]
R=T.copy()
for c in cells: R[c]-=T[c].mean(0)
# Mardia (residuals, df 40)
S=R.T@R/40; Si=np.linalg.inv(S); D=R@Si@R.T
b1=(D**3).sum()/n**2; b2=(np.diag(D)**2).mean()
skew_stat=n*b1/6; skew_df=k*(k+1)*(k+2)/6; p_skew=stats.chi2.sf(skew_stat,skew_df)
kurt_z=(b2-k*(k+2))/np.sqrt(8*k*(k+2)/n); p_kurt=2*stats.norm.sf(abs(kurt_z))
# Box's M across 8 cells (6 obs each)
covs=[np.cov(T[c].T) for c in cells]; ni=np.array([len(c) for c in cells]); Sp=sum((m-1)*C for m,C in zip(ni,covs))/(n-8)
M=(n-8)*np.log(np.linalg.det(Sp))-sum((m-1)*np.log(np.linalg.det(C)) for m,C in zip(ni,covs))
g=8; c1=(2*k**2+3*k-1)/(6*(k+1)*(g-1))*(sum(1/(ni-1))-1/(n-g)); dfM=k*(k+1)*(g-1)/2
p_box=stats.chi2.sf(M*(1-c1),dfM)
# Box's M for the factor margins (N groups: 12 each, W groups: 24 each) using within-cell residuals
def boxM(groups):
    covs=[np.cov(R[gidx].T,ddof=1) for gidx in groups]; ni=np.array([len(gidx) for gidx in groups]); gg=len(groups)
    Sp=sum((m-1)*C for m,C in zip(ni,covs))/(ni.sum()-gg)
    M=(ni.sum()-gg)*np.log(np.linalg.det(Sp))-sum((m-1)*np.log(np.linalg.det(C)) for m,C in zip(ni,covs))
    c1=(2*k**2+3*k-1)/(6*(k+1)*(gg-1))*(sum(1/(ni-1))-1/(ni.sum()-gg)); return stats.chi2.sf(M*(1-c1),k*(k+1)*(gg-1)/2)
p_boxN=boxM([np.where(N==l)[0] for l in levels]); p_boxW=boxM([np.where(Wt==w)[0] for w in (1,0)])
# PERMDISP: distances to group centroids (cells), ANOVA on distances for N and W margins, permutation
def disp_test(lab, B=9999):
    groups=np.unique(lab); d=np.zeros(n)
    for gv in groups:
        idx=lab==gv; d[idx]=np.linalg.norm(T[idx]-T[idx].mean(0),axis=1)
    def F(dd):
        gm=dd.mean(); ssb=sum((lab==gv).sum()*(dd[lab==gv].mean()-gm)**2 for gv in groups); ssw=sum(((dd[lab==gv]-dd[lab==gv].mean())**2).sum() for gv in groups)
        return (ssb/(len(groups)-1))/(ssw/(n-len(groups)))
    f0=F(d); cnt=sum(F(rng.permutation(d))>=f0 for _ in range(B)); return f0,(cnt+1)/(B+1)
cell_lab=np.array([f'{N[u]}_{Wt[u]}' for u in range(n)])
pdN=disp_test(N); pdW=disp_test(Wt); pdC=disp_test(cell_lab)
# PERMANOVA (Euclidean on scores) with restricted permutations
def ss_terms(Y,Nl,Wl):
    gm=Y.mean(0); mN={l:Y[Nl==l].mean(0) for l in levels}; mW={w:Y[Wl==w].mean(0) for w in (1,0)}
    cm={(l,w):Y[(Nl==l)&(Wl==w)].mean(0) for l in levels for w in (1,0)}
    ssN=sum(12*((mN[l]-gm)**2).sum() for l in levels); ssW=sum(24*((mW[w]-gm)**2).sum() for w in (1,0))
    ssI=sum(6*((cm[(l,w)]-mN[l]-mW[w]+gm)**2).sum() for l in levels for w in (1,0))
    ssE=sum(((Y[u]-cm[(Nl[u],Wl[u])])**2).sum() for u in range(n))
    return dict(N=(ssN/3)/(ssE/40),W=(ssW/1)/(ssE/40),NxW=(ssI/3)/(ssE/40)), dict(N=ssN,W=ssW,NxW=ssI,E=ssE)
F0,SS=ss_terms(T,N,Wt); B=9999; cntN=cntW=cntI=0
Nc=np.zeros((n,3))
for j in range(3): Nc[:,j]=(N==levels[j])*1.-(N==150)
Wc=np.where(Wt==1,1.,-1.)[:,None]; Za=np.column_stack([np.ones(n),Nc,Wc]); fit=Za@np.linalg.lstsq(Za,T,rcond=None)[0]; res=T-fit
for _ in range(B):
    Wp=Wt.copy(); Np=N.copy()
    for l in levels: idx=np.where(N==l)[0]; Wp[idx]=rng.permutation(Wt[idx])
    for w in (1,0): idx=np.where(Wt==w)[0]; Np[idx]=rng.permutation(N[idx])
    cntW+=ss_terms(T,N,Wp)[0]['W']>=F0['W']; cntN+=ss_terms(T,Np,Wt)[0]['N']>=F0['N']
    cntI+=ss_terms(fit+res[rng.permutation(n)],N,Wt)[0]['NxW']>=F0['NxW']
perm=dict(N=(cntN+1)/(B+1),W=(cntW+1)/(B+1),NxW=(cntI+1)/(B+1))
R2={t:SS[t]/sum(SS.values()) for t in ('N','W','NxW')}
# canonical structure (discriminant) for each term: eigenvectors of E^-1 H; structure correlations with PCs
def canon(term):
    gm=T.mean(0); cm={(l,w):T[(N==l)&(Wt==w)].mean(0) for l in levels for w in (1,0)}
    E=sum(np.outer(T[u]-cm[(N[u],Wt[u])],T[u]-cm[(N[u],Wt[u])]) for u in range(n))
    if term=='N': H=sum(12*np.outer(T[N==l].mean(0)-gm,T[N==l].mean(0)-gm) for l in levels)
    else: H=sum(24*np.outer(T[Wt==w].mean(0)-gm,T[Wt==w].mean(0)-gm) for w in (1,0))
    ev,vec=np.linalg.eig(np.linalg.inv(E)@H); o=np.argsort(-ev.real); ev=ev.real[o]; vec=vec.real[:,o]
    v=vec[:,0]; score=R@v  # within-group canonical variate
    struct=[np.corrcoef(score,R[:,c])[0,1] for c in range(k)]
    stdcoef=v*np.sqrt(np.diag(E/40)); stdcoef=stdcoef/np.abs(stdcoef).max()
    return dict(eig=ev[:3].tolist(), share1=float(ev[0]/ev[ev>1e-12].sum()), struct=struct, stdcoef=stdcoef.tolist())
out=dict(mardia=dict(skew=skew_stat,df=skew_df,p=p_skew,kurt_z=kurt_z,p_kurt=p_kurt),boxM_cells=p_box,boxM_N=p_boxN,boxM_W=p_boxW,
         permdisp=dict(N=pdN,W=pdW,cells=pdC),permanova=dict(F=F0,p=perm,R2=R2),canon=dict(N=canon('N'),W=canon('W')))
json.dump(out,open('checks5.json','w'),indent=1,default=float)
print(json.dumps(out,indent=1,default=float))

m=N>0; Tf,Nf,Wf=T[m],N[m],Wt[m]; lv=(50,100,150); nf=len(Tf)
def F_N(Y,Nl,Wl):
    gm=Y.mean(0); cm={(l,w):Y[(Nl==l)&(Wl==w)].mean(0) for l in lv for w in (1,0)}
    ssN=sum(12*((Y[Nl==l].mean(0)-gm)**2).sum() for l in lv); ssE=sum(((Y[u]-cm[(Nl[u],Wl[u])])**2).sum() for u in range(nf))
    return (ssN/2)/(ssE/(nf-6)), ssN/((Y-gm)**2).sum()
f0,r2=F_N(Tf,Nf,Wf); cnt=0
for _ in range(9999):
    Np=Nf.copy()
    for w in (1,0): idx=np.where(Wf==w)[0]; Np[idx]=rng.permutation(Nf[idx])
    cnt+=F_N(Tf,Np,Wf)[0]>=f0
out['fert']=dict(F=f0,R2=r2,p=(cnt+1)/10000)
sc={}
for c_ in range(3):
    sc[f'PC{c_+1}']=dict(mN=[float(T[N==l,c_].mean()) for l in levels],mW=[float(T[Wt==w,c_].mean()) for w in (1,0)])
out['means']=sc
json.dump(out,open('checks5.json','w'),indent=1,default=float); print(out['fert'],out['means'])
