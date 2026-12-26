import numpy as np, json, time
from core import *
from scipy import stats

def segment_full(lam, y, tau, Lmin=10, Lmax=400):
    n = len(y)
    F = {}; S = {}
    for i in range(n - Lmin + 1):
        jmax = min(n, i + Lmax)
        x = lam[i:jmax]; yy = y[i:jmax]; t = tau[i:jmax]; k = np.arange(1, len(x) + 1)
        sx, sy, sxx, sxy = np.cumsum(x), np.cumsum(yy), np.cumsum(x*x), np.cumsum(x*yy)
        den = k*sxx - sx**2
        with np.errstate(divide='ignore', invalid='ignore'):
            m = np.where(den > 0, (k*sxy - sx*sy)/den, 0.); c = (sy - m*sx)/k
        Rm = yy[None, :] - (m[:, None]*x[None, :] + c[:, None]); mask = np.tri(len(k), dtype=bool)
        ok = np.where(mask, np.abs(Rm) <= t[None, :], True).all(1); sse = np.where(mask, Rm**2, 0).sum(1)
        F[i] = ok; S[i] = sse
    INF = 10**9; best = [(INF, np.inf, -1)]*(n+1); best[0] = (0, 0., -1)
    for e in range(Lmin, n+1):
        cand = (INF, np.inf, -1)
        for s in range(max(0, e-Lmax), e-Lmin+1):
            if best[s][0] >= INF: continue
            L = e - s
            if F[s][L-1]: c_ = (best[s][0]+1, best[s][1]+S[s][L-1], s)
            elif L == Lmin: c_ = (best[s][0]+1001, best[s][1]+S[s][L-1], s)
            else: continue
            if (c_[0], c_[1]) < (cand[0], cand[1]): cand = c_
        best[e] = cand
    segs, e = [], n
    while e > 0:
        s = best[e][2]; segs.append((s, e-1, bool(F[s][e-1-s]))); e = s
    return segs[::-1]

