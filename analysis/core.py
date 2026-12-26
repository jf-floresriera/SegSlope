"""Replicates limma lmFit + eBayes (Smyth 2004) band by band, plus classical OLS."""
import numpy as np, openpyxl
from scipy import stats, special, optimize

def load(path='data.xlsx'):
    ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    wl = np.array(rows[0][2:], float)
    N = np.array([r[0] for r in rows[1:]], float)
    W = np.array([1.0 if r[1] == 'SW' else 0.0 for r in rows[1:]])
    Y = np.array([r[2:] for r in rows[1:]], float)
    return wl, N, W, Y

def design(N, W, kind='linear'):
    if kind == 'linear':
        return np.column_stack([np.ones_like(N), N, W, N * W]), ['Intercept', 'N', 'W', 'N:W']
    lev = [50, 100, 150]
    D = [np.ones_like(N)] + [(N == l) * 1.0 for l in lev] + [W] + [(N == l) * W for l in lev]
    return np.column_stack(D), ['I', 'N50', 'N100', 'N150', 'W', 'N50:W', 'N100:W', 'N150:W']

def trigamma_inverse(x):
    y = 0.5 + 1 / x
    for _ in range(50):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / x) / special.polygamma(2, y)
        y += dif
        if np.max(-dif / y) < 1e-8:
            break
    return y

def fit_fdist(s2, d):
    z = np.log(s2)
    e = z - special.digamma(d / 2) + np.log(d / 2)
    emean = e.mean()
    evar = np.sum((e - emean) ** 2) / (len(e) - 1) - special.polygamma(1, d / 2)
    if evar > 0:
        d0 = 2 * trigamma_inverse(evar)
        s20 = np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2))
    else:
        d0, s20 = np.inf, np.exp(emean)
    return d0, s20

def lmfit(Y, X):
    XtXi = np.linalg.inv(X.T @ X)
    B = XtXi @ X.T @ Y                       # p x G
    R = Y - X @ B
    d = X.shape[0] - X.shape[1]
    s2 = (R ** 2).sum(0) / d
    return dict(B=B, s2=s2, d=d, unscaled=np.diag(XtXi), XtXi=XtXi, R=R)

def ebayes(f):
    d0, s20 = fit_fdist(f['s2'], f['d'])
    d = f['d']
    s2post = (d0 * s20 + d * f['s2']) / (d0 + d) if np.isfinite(d0) else np.full_like(f['s2'], s20)
    se_c = np.sqrt(f['s2'][None, :] * f['unscaled'][:, None])
    se_m = np.sqrt(s2post[None, :] * f['unscaled'][:, None])
    t_c, t_m = f['B'] / se_c, f['B'] / se_m
    p_c = 2 * stats.t.sf(np.abs(t_c), d)
    p_m = 2 * stats.t.sf(np.abs(t_m), d + d0)
    return dict(d0=d0, s20=s20, s2post=s2post, delta=d0 / (d0 + d), t_c=t_c, t_m=t_m,
                p_c=p_c, p_m=p_m, se_m=se_m, df_tot=d + d0)

def bh(p):
    p = np.asarray(p); n = p.shape[-1]
    o = np.argsort(p, axis=-1)
    ps = np.take_along_axis(p, o, -1) * n / np.arange(1, n + 1)
    ps = np.minimum.accumulate(ps[..., ::-1], axis=-1)[..., ::-1]
    out = np.empty_like(ps); np.put_along_axis(out, o, np.minimum(ps, 1), -1)
    return out

def mod_F(f, e, idx):
    """moderated F for coefficients idx (limma classifyTestsF-like, using correlation of coefs)."""
    C = f['XtXi'][np.ix_(idx, idx)]
    Ci = np.linalg.inv(C)
    B = f['B'][idx]
    q = len(idx)
    num = np.einsum('ig,ij,jg->g', B, Ci, B) / q
    Fm = num / e['s2post']; Fc = num / f['s2']
    return stats.f.sf(Fm, q, e['df_tot']), stats.f.sf(Fc, q, f['d'])

def runs(mask, wl):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1]: j += 1
            out.append((int(wl[i]), int(wl[j]), i, j)); i = j + 1
        else: i += 1
    return out
