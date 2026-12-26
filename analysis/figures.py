"""Draws Figures 2-8 (fonts 7-9 pt, main lines about 0.3 mm, TrueType fonts).
Reads res5.json and arr5.npz, written by analysis5.py."""
import json, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R = json.load(open('res5.json')); a = np.load('arr5.npz')
T, V, B, N, Wt, wl, segs, q95, ev, Y = (a[k] for k in ('T', 'V', 'B', 'N', 'Wt', 'wl', 'segs', 'q95', 'ev', 'Y'))
lsegs = segs[segs[:, 2].astype(bool)]; W = 6.2; DOSES = (0, 50, 100, 150)
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2,
    'legend.fontsize': 7.2, 'axes.titlesize': 8, 'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .5, 'legend.frameon': False, 'axes.grid': True, 'axes.axisbelow': True, 'grid.color': '#e6e6e6', 'grid.linewidth': .43,
    'pdf.fonttype': 42, 'figure.constrained_layout.use': True})
NC = {0: '#9ecae1', 50: '#4292c6', 100: '#08519c', 150: '#08306b'}
os.makedirs('figures', exist_ok=True)
def save(fig, n): fig.savefig(f'figures/Figure_{n}.pdf'); plt.close(fig)
HA = 'kg N ha$^{-1}$'
# 2: mean spectra
fig, ax = plt.subplots(figsize=(W, 2.35))
for l in DOSES:
    for w, ls in ((1, '-'), (0, '--')):
        ax.plot(wl, Y[(N == l) & (Wt == w)].mean(0), color=NC[l], lw=.85, ls=ls, label=f'N{l}–{"I" if w else "WI"}')
ax.set(xlim=(350, 2500), xlabel='Wavelength (nm)', ylabel='Reflectance'); ax.legend(ncol=2, loc='upper right'); save(fig, 2)
# 3: segmentation
gm = Y.mean(0); fig, axs = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True)
for ax, (lo, hi) in zip(axs, ((350, 2500), (450, 800))):
    m = (wl >= lo) & (wl <= hi); ax.plot(wl[m], gm[m], '.', color='#c8c8c8', ms=1.5, rasterized=False); q = 0
    for i, j, ok in segs:
        if wl[j] < lo or wl[i] > hi: continue
        lam = wl[i:j + 1]; cf = np.polyfit(lam, gm[i:j + 1], 1)
        ax.plot(lam, np.polyval(cf, lam), color='#c0392b' if not ok else ('#1f5fa8' if q % 2 == 0 else '#d9822b'), lw=.95); q += 1
        ax.axvline(wl[i], color='#dcdcdc', lw=.43, zorder=0)
    ax.grid(False); ax.set(xlim=(lo, hi), xlabel='Wavelength (nm)')
axs[0].set_ylabel('Reflectance'); axs[0].set_title('(A) 350–2500 nm'); axs[1].set_title('(B) Detail, 450–800 nm'); save(fig, 3)
# 4: slopes
def steps(ax, vals, **kw):
    for q, (i, j, ok) in enumerate(lsegs): ax.plot([wl[i], wl[j]], [vals[q]] * 2, **kw)
fig, axs = plt.subplots(2, 1, figsize=(W, 3.0), sharex=True)
for l in DOSES: steps(axs[0], B[N == l].mean(0), color=NC[l], lw=1.3)
for w, ls in ((1, '-'), (0, '--')): steps(axs[1], B[Wt == w].mean(0), color='#333333', lw=1.1, ls=ls)
for ax in axs: ax.axhline(0, color='k', lw=.43)
fig.supylabel('Slope (reflectance per 100 nm)', fontsize=8)
axs[0].set_title('(A) By nitrogen dose'); axs[1].set_title('(B) By water regime')
axs[0].legend([Line2D([], [], color=NC[l], lw=1.3) for l in DOSES], [f'{l} {HA}' for l in DOSES], ncol=2)
axs[1].legend([Line2D([], [], color='#333333'), Line2D([], [], color='#333333', ls='--')], ['Continuous irrigation (I)', 'Irrigation withheld (WI)'])
axs[1].set(xlabel='Wavelength (nm)', xlim=(350, 2500)); save(fig, 4)
# 5: parallel analysis
k = np.arange(1, 13); fig, ax = plt.subplots(figsize=(4.2, 2.1))
ax.plot(k, ev[:12], 'o-', color='#1f5fa8', ms=3.5, lw=.95, label='Observed eigenvalues')
ax.plot(k, q95[:12], 's--', color='#d9822b', ms=3, lw=.85, label='95th percentile, permuted data')
for i in range(3): ax.annotate(f'{100*R["pv"][i]:.1f}%', (k[i], ev[i]), (6, 3), textcoords='offset points', fontsize=7.2)
ax.set(xlabel='Component', ylabel='Eigenvalue', xticks=k); ax.legend(); save(fig, 5)
# 6: loadings
fig, axs = plt.subplots(3, 1, figsize=(W, 3.45), sharex=True)
for c, ax in enumerate(axs):
    for q, (i, j, ok) in enumerate(lsegs): ax.fill_between([wl[i], wl[j]], 0, V[c, q], color='#1f5fa8' if V[c, q] > 0 else '#d9822b', alpha=.85, lw=0)
    ax.axhline(0, color='k', lw=.5)
    for s in (1, -1): ax.axhline(s / np.sqrt(V.shape[1]), color='#777777', lw=.5, ls=':')
    ax.set_title(f'({"ABC"[c]}) PC{c+1} ({100*R["pv"][c]:.1f}%)')
fig.supylabel('Loading', fontsize=8); axs[2].set(xlabel='Wavelength (nm)', xlim=(350, 2500)); save(fig, 6)
# 7: scores
mk = {1: 'o', 0: '^'}; fig, axs = plt.subplots(1, 2, figsize=(W, 2.7))
for ax, (i, j), t in zip(axs, ((0, 1), (1, 2)), 'AB'):
    for l in DOSES:
        for w in (1, 0):
            m = (N == l) & (Wt == w); ax.scatter(T[m, i], T[m, j], s=17, marker=mk[w], facecolor=NC[l] if w else 'white', edgecolor=NC[l], lw=.9)
    for w, mm in ((1, 'P'), (0, 'X')): ax.scatter(T[Wt == w, i].mean(), T[Wt == w, j].mean(), s=70, marker=mm, color='#d9822b', edgecolor='k', lw=.6, zorder=5)
    ax.axhline(0, color='k', lw=.43); ax.axvline(0, color='k', lw=.43); ax.set_title(f'({t})')
    ax.set(xlabel=f'PC{i+1} ({100*R["pv"][i]:.1f}%)', ylabel=f'PC{j+1} ({100*R["pv"][j]:.1f}%)')
h = [Line2D([], [], marker='o', ls='', color=NC[l], ms=4.5) for l in DOSES] + [Line2D([], [], marker='o', ls='', color='#777777', ms=4.5),
    Line2D([], [], marker='^', ls='', mfc='white', mec='#777777', ms=4.5), Line2D([], [], marker='P', ls='', color='#d9822b', mec='k', ms=7), Line2D([], [], marker='X', ls='', color='#d9822b', mec='k', ms=7)]
fig.legend(h, [f'{l} {HA}' for l in DOSES] + ['I (filled)', 'WI (open)', 'Mean, I', 'Mean, WI'], ncol=4, loc='outside lower center'); save(fig, 7)
# 8: cross-validation
fig, axs = plt.subplots(1, 2, figsize=(W, 2.3)); col = ['#bdbdbd', '#f3c08a', '#1f5fa8', '#9ab6d8']; e = {'lw': .7, 'capsize': 2}
mN = ['full', 'pls_slopes', 'pcs', 'pc1']; mW = ['full', 'pls_slopes', 'pcs', 'pcw']
axs[0].bar(range(4), [R['cvN'][m]['rmse'] for m in mN], yerr=[R['cvN'][m]['sd'] for m in mN], color=col, width=.6, error_kw=e)
axs[1].bar(range(4), [100 * R['cvW'][m]['acc'] for m in mW], yerr=[100 * R['cvW'][m]['sd'] for m in mW], color=col, width=.6, error_kw=e)
axs[1].axhline(50, color='k', lw=.6, ls=':')
axs[0].set_xticks(range(4), ['PLS,\nspectrum', 'PLS,\nslopes', 'LR,\nretained\nPCs', 'LR,\nN-related\nPC'], fontsize=7); axs[1].set_xticks(range(4), ['PLS-DA,\nspectrum', 'PLS-DA,\nslopes', 'LDA,\nretained\nPCs', 'LDA,\nwater\nPCs'], fontsize=7)
axs[0].set(ylabel=f'RMSECV ({HA})', ylim=(0, 55), title='(A) Nitrogen dose'); axs[1].set(ylabel='Accuracy (%)', ylim=(0, 100), title='(B) Water regime'); save(fig, 8)
