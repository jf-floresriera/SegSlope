"""Segment slopes -> PCA (correlation) -> multivariate factorial analysis; permutation, HC3, bootstrap stability, CV."""
import json, numpy as np
from scipy import stats
from core import load
from seglib import segment_full
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

rng = np.random.default_rng(2026)
wl, N, Wsw, Y = load('data.xlsx'); Wt = 1 - Wsw
levels = (0, 50, 100, 150); n = len(N)
cells = [np.where((N == l) & (Wt == w))[0] for l in levels for w in (1, 0)]
LMIN, LMAX = 10, 400

def pooled_sd(Yt, Nt, Wt_):
    R = np.zeros_like(Yt); df = 0
    for l in levels:
        for w in (1, 0):
            m = (Nt == l) & (Wt_ == w)
            if m.sum(): R[m] = Yt[m] - Yt[m].mean(0); df += m.sum() - 1
    return np.sqrt((R ** 2).sum(0) / df)
BB_DRAWS = 4000
def bb_constant(Yt, draws=BB_DRAWS, seed=99):
    # Bayesian bootstrap (Rubin 1981): posterior draws of the mean spectrum; constant of the simultaneous 95% band
    r = np.random.default_rng(seed); nn = len(Yt)
    se = Yt.std(0, ddof=1) / np.sqrt(nn); yb = Yt.mean(0)
    D = r.dirichlet(np.ones(nn), draws); mu = D @ Yt
    return float(np.percentile((np.abs(mu - yb) / se).max(1), 95)), se
def segment_spectrum(Yt, Nt=None, Wt_=None, draws=BB_DRAWS):
    c, se = bb_constant(Yt, draws)
    return segment_full(wl, Yt.mean(0), c * se, LMIN, LMAX)
def slopes(Yt, segs):
    out = []
    for a, b, ok in segs:
        lam = wl[a:b + 1]; c = lam - lam.mean(); out.append((Yt[:, a:b + 1] * c).sum(1) / (c ** 2).sum() * 100)
    return np.array(out).T
def pca_fit(Z):
    mu, sd = Z.mean(0), Z.std(0, ddof=1); Zs = (Z - mu) / sd
    U, s, Vt = np.linalg.svd(Zs, full_matrices=False)
    ev = s ** 2 / (len(Z) - 1)
    return dict(mu=mu, sd=sd, ev=ev, pv=ev / ev.sum(), V=Vt, T=Zs @ Vt.T)
def parallel_k(Z, B=500, rng=rng):
    ev = pca_fit(Z)['ev']; sims = []
    for _ in range(B):
        Zp = np.column_stack([rng.permutation(Z[:, j]) for j in range(Z.shape[1])]); sims.append(pca_fit(Zp)['ev'])
    q = np.percentile(sims, 95, axis=0); m = min(len(ev), len(q))
    k = int(np.argmax(ev[:m] < q[:m])) if (ev[:m] < q[:m]).any() else m
    return k, q

# ------------------------------------------------ full-data analysis
segs = segment_spectrum(Y, N, Wt); lin = np.array([s[2] for s in segs])
Bfull = slopes(Y, segs); B = Bfull[:, lin]; segnames = [(int(wl[a]), int(wl[b])) for a, b, ok in segs if ok]
P = pca_fit(B); K, q95 = parallel_k(B)
c_full, se_full = bb_constant(Y); tau_full = c_full * se_full; gm = Y.mean(0); seginfo = []
for (a_, b_, ok_) in segs:
    lam_ = wl[a_:b_ + 1]; cf_ = np.polyfit(lam_, gm[a_:b_ + 1], 1); dev_ = np.abs(gm[a_:b_ + 1] - np.polyval(cf_, lam_))
    seginfo.append(dict(lo=int(wl[a_]), hi=int(wl[b_]), n=int(b_ - a_ + 1), linear=bool(ok_), maxratio=float((dev_ / tau_full[a_:b_ + 1]).max())))
bs = np.array([sum(1 / np.arange(i, B.shape[1] + 1)) / B.shape[1] for i in range(1, B.shape[1] + 1)])[:len(P['pv'])]
R = dict(c_band=c_full, tau_range=[float(tau_full.min()), float(tau_full.max())], seginfo=seginfo, nseg=len(segs), nlin=int(lin.sum()), k_parallel=K, k_broken=int(np.argmax(P['pv'] < bs)), k_kaiser=int((P['ev'] > 1).sum()),
         ev=P['ev'][:10].tolist(), pv=P['pv'][:10].tolist(), q95=q95[:10].tolist())
T = P['T'][:, :K]

# effect-coded design for HC3 and permutation of interaction
Nc = np.zeros((n, 3))
for j in range(3): Nc[:, j] = (N == levels[j]) * 1. - (N == 150)
Wc = np.where(Wt == 1, 1., -1.)[:, None]
Z = np.column_stack([np.ones(n), Nc, Wc, Nc * Wc]); ZtZi = np.linalg.inv(Z.T @ Z); hlev = np.einsum('ij,jk,ik->i', Z, ZtZi, Z)
terms = {'N': [1, 2, 3], 'W': [4], 'NxW': [5, 6, 7]}
def anova(y):
    cm = {(l, w): y[(N == l) & (Wt == w)].mean() for l in levels for w in (1, 0)}
    res = np.array([y[u] - cm[(N[u], Wt[u])] for u in range(n)]); mse = (res ** 2).sum() / 40; gm = y.mean()
    mN = np.array([y[N == l].mean() for l in levels]); mW = np.array([y[Wt == w].mean() for w in (1, 0)])
    ss = dict(N=12 * ((mN - gm) ** 2).sum(), W=24 * ((mW - gm) ** 2).sum(),
              NxW=6 * sum((cm[(l, w)] - mN[i] - mW[j] + gm) ** 2 for i, l in enumerate(levels) for j, w in enumerate((1, 0))))
    df = dict(N=3, W=1, NxW=3)
    out = {t: dict(F=ss[t] / df[t] / mse, p=stats.f.sf(ss[t] / df[t] / mse, df[t], 40), eta=ss[t] / (ss[t] + 40 * mse)) for t in ss}
    out['mN'] = mN; out['mW'] = mW; out['mse'] = mse; out['cm'] = cm
    return out
def hc3(y, idx):
    b = ZtZi @ Z.T @ y; r = y - Z @ b; V = ZtZi @ (Z.T * (r / (1 - hlev)) ** 2) @ Z @ ZtZi
    w = b[idx] @ np.linalg.inv(V[np.ix_(idx, idx)]) @ b[idx]; return stats.f.sf(w / len(idx), len(idx), 40)
def sscp(Yk, Nl, Wl):
    cmv = {(l, w): Yk[(Nl == l) & (Wl == w)].mean(0) for l in levels for w in (1, 0)}
    E = sum(np.outer(Yk[u] - cmv[(Nl[u], Wl[u])], Yk[u] - cmv[(Nl[u], Wl[u])]) for u in range(n))
    gm = Yk.mean(0); mN = {l: Yk[Nl == l].mean(0) for l in levels}; mW = {w: Yk[Wl == w].mean(0) for w in (1, 0)}
    H = dict(N=sum(12 * np.outer(mN[l] - gm, mN[l] - gm) for l in levels),
             W=sum(24 * np.outer(mW[w] - gm, mW[w] - gm) for w in (1, 0)),
             NxW=sum(6 * np.outer(cmv[(l, w)] - mN[l] - mW[w] + gm, cmv[(l, w)] - mN[l] - mW[w] + gm) for l in levels for w in (1, 0)))
    return H, E
def pillai(Yk, Nl=N, Wl=Wt):
    H, E = sscp(Yk, Nl, Wl); k = Yk.shape[1]; out = {}
    for t, h in (('N', 3), ('W', 1), ('NxW', 3)):
        V = float(np.trace(H[t] @ np.linalg.inv(H[t] + E))); s = min(k, h); m = (abs(k - h) - 1) / 2; nn = (40 - k - 1) / 2
        F = (2 * nn + s + 1) / (2 * m + s + 1) * V / (s - V); d1 = s * (2 * m + s + 1); d2 = s * (2 * nn + s + 1)
        out[t] = dict(V=V, F=F, df1=d1, df2=d2, p=float(stats.f.sf(F, d1, d2)))
    return out
uni = {}
for c in range(K):
    a = anova(T[:, c]); uni[f'PC{c+1}'] = {t: dict(F=float(a[t]['F']), p=float(a[t]['p']), eta=float(a[t]['eta']), p_hc3=float(hc3(T[:, c], terms[t]))) for t in terms}
    uni[f'PC{c+1}']['mN'] = a['mN'].tolist(); uni[f'PC{c+1}']['mW'] = a['mW'].tolist()
    uni[f'PC{c+1}']['cm'] = {f'{l}_{"I" if w else "WI"}': float(a['cm'][(l, w)]) for l in levels for w in (1, 0)}
    # contrast C1 on PC scores
    mse = a['mse']; c1 = -a['mN'][0] + a['mN'][1:].mean(); se = np.sqrt(mse * (1 + 3 / 9) / 12)
    uni[f'PC{c+1}']['C1'] = [float(c1), float(se), float(2 * stats.t.sf(abs(c1 / se), 40))]
    for nm, cc in (('C2', np.array([0, -1, .5, .5])), ('C3', np.array([0, 0, -1, 1]))):
        e_ = cc @ a['mN']; se_ = np.sqrt(mse * (cc ** 2).sum() / 12); uni[f'PC{c+1}'][nm] = [float(e_), float(se_), float(2 * stats.t.sf(abs(e_ / se_), 40))]
    dW = a['mW'][0] - a['mW'][1]; seW = np.sqrt(mse * (2 / 24)); uni[f'PC{c+1}']['DW'] = [float(dW), float(seW)]
R['univariate'] = uni
R['manova'] = pillai(T)
# exact permutation tests (PCA is label-free): N permuted within W, W permuted within N; interaction by residual permutation
Bp = 9999
def perm_main(term):
    obs = R['manova'][term]['V']; cnt = 0
    for _ in range(Bp):
        Nl, Wl = N.copy(), Wt.copy()
        if term == 'W':
            for l in levels: idx = np.where(N == l)[0]; Wl[idx] = rng.permutation(Wt[idx])
        else:
            for w in (1, 0): idx = np.where(Wt == w)[0]; Nl[idx] = rng.permutation(N[idx])
        cnt += pillai(T, Nl, Wl)[term]['V'] >= obs - 1e-12
    return (cnt + 1) / (Bp + 1)
def perm_int():
    Za = np.column_stack([np.ones(n), Nc, Wc]); fit = Za @ np.linalg.lstsq(Za, T, rcond=None)[0]; res = T - fit
    obs = R['manova']['NxW']['V']; cnt = 0
    for _ in range(Bp):
        Tp = fit + res[rng.permutation(n)]; cnt += pillai(Tp)['NxW']['V'] >= obs - 1e-12
    return (cnt + 1) / (Bp + 1)
R['perm'] = dict(N=perm_main('N'), W=perm_main('W'), NxW=perm_int(), B=Bp)
# loadings
R['loadings'] = {f'PC{c+1}': [(segnames[i][0], segnames[i][1], float(P['V'][c, i])) for i in range(len(segnames))] for c in range(K)}
# bootstrap stability of loadings (Tucker congruence), stratified by treatment, fixed segmentation
cong = []
for _ in range(1000):
    idx = np.concatenate([rng.choice(c, 6, replace=True) for c in cells]); Pb = pca_fit(B[idx])
    row = []
    for c in range(K):
        phi = np.abs(Pb['V'][:K] @ P['V'][c]); row.append(phi.max())
    cong.append(row)
cong = np.array(cong); R['congruence'] = dict(median=np.median(cong, 0).tolist(), p05=np.percentile(cong, 5, 0).tolist(), frac85=(cong > .85).mean(0).tolist())

# ------------------------------------------------ cross-validation
def plsfit(Xtr, ytr, Xte, kmax=5, scale=True):
    kmax = min(kmax, Xtr.shape[1]); folds = np.arange(len(ytr)) % 5; best, bk = np.inf, 1
    for k in range(1, kmax + 1):
        err = 0
        for g in range(5):
            tr = folds != g; err += ((PLSRegression(k, scale=scale).fit(Xtr[tr], ytr[tr]).predict(Xtr[~tr]).ravel() - ytr[~tr]) ** 2).sum()
        if err < best: best, bk = err, k
    return PLSRegression(bk, scale=scale).fit(Xtr, ytr).predict(Xte).ravel()
def ols(Xtr, ytr, Xte):
    A1 = np.column_stack([np.ones(len(Xtr)), Xtr]); b = np.linalg.lstsq(A1, ytr, rcond=None)[0]
    return np.column_stack([np.ones(len(Xte)), Xte]) @ b
methN = ['full', 'pls_slopes', 'pcs', 'pc1']; methW = ['full', 'pls_slopes', 'pcs', 'pcw']
predN = {k: [] for k in methN}; accW = {k: [] for k in methW}; ks = []; cs = []
REP = 20
for rep in range(REP):
    fold = np.empty(n, int)
    for c in cells: fold[c] = rng.permutation(6)
    PN = {k: np.empty(n) for k in methN}; PW = {k: np.empty(n) for k in methW}
    for g in range(6):
        tr, te = fold != g, fold == g
        sg = segment_spectrum(Y[tr], draws=2000); ok = np.array([s[2] for s in sg])
        Btr, Bte = slopes(Y[tr], sg)[:, ok], slopes(Y[te], sg)[:, ok]
        Pt = pca_fit(Btr); kk, _ = parallel_k(Btr, B=200); kk = max(kk, 1); ks.append(kk); cs.append(len(sg))
        Ttr = Pt['T'][:, :kk]; Tte = ((Bte - Pt['mu']) / Pt['sd']) @ Pt['V'][:kk].T
        PN['full'][te] = plsfit(Y[tr], N[tr], Y[te], scale=False)
        PN['pls_slopes'][te] = plsfit(Btr, N[tr], Bte)
        PN['pcs'][te] = ols(Ttr, N[tr], Tte)
        # PC most associated with N in training (largest eta for N)
        etas = [anova_tr for anova_tr in [None]]
        best = int(np.argmax([np.corrcoef(Ttr[:, c], N[tr] > 0)[0, 1] ** 2 for c in range(kk)]))
        PN['pc1'][te] = ols(Ttr[:, [best]], N[tr], Tte[:, [best]])
        # water classification (I vs WI)
        yw = Wt[tr]
        PW['full'][te] = (plsfit(Y[tr], yw.astype(float), Y[te], scale=False) > .5).astype(float)
        PW['pls_slopes'][te] = (plsfit(Btr, yw.astype(float), Bte) > .5).astype(float)
        PW['pcs'][te] = LDA().fit(Ttr, yw).predict(Tte)
        # water-related components: retained components other than the nitrogen-related one
        wc = [c for c in range(kk) if c != best] or [best]
        PW['pcw'][te] = LDA().fit(Ttr[:, wc], yw).predict(Tte[:, wc])
    for k in methN: predN[k].append(PN[k])
    for k in methW: accW[k].append((PW[k] == Wt).mean())
cv = {}
for k in methN:
    pr = np.array(predN[k]); rm = np.sqrt(((pr - N) ** 2).mean(1)); r2 = 1 - ((pr - N) ** 2).sum(1) / ((N - N.mean()) ** 2).sum()
    cv[k] = dict(rmse=float(rm.mean()), sd=float(rm.std()), r2=float(r2.mean()), acc=float(((pr > 25) == (N > 0)).mean()), acc_sd=float(((pr > 25) == (N > 0)).mean(1).std()))
R['cvN'] = cv; R['cvW'] = {k: dict(acc=float(np.mean(v)), sd=float(np.std(v))) for k, v in accW.items()}
from collections import Counter
R['k_cv'] = dict(Counter(ks)); R['nseg_cv'] = [min(cs), max(cs)]
json.dump(R, open('res5.json', 'w'), indent=1, default=float)
np.savez('arr5.npz', T=P['T'][:, :6], V=P['V'][:6], B=B, N=N, Wt=Wt, wl=wl, Y=Y, segs=np.array([(a, b, ok) for a, b, ok in segs]), q95=q95, ev=P['ev'], cong=cong)
print(json.dumps({k: v for k, v in R.items() if k not in ('loadings',)}, default=float)[:5000])
