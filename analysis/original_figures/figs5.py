import json, numpy as np, matplotlib, shutil
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R = json.load(open('res5.json')); a = np.load('arr5.npz')
T, V, B, N, Wt, wl, segs, q95, ev, Y = a['T'], a['V'], a['B'], a['N'], a['Wt'], a['wl'], a['segs'], a['q95'], a['ev'], a['Y']
lin = segs[:, 2].astype(bool); lsegs = segs[lin]
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .7, 'legend.frameon': False, 'savefig.dpi': 400, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'grid.linewidth': .5})
NC = {0: '#9ecae1', 50: '#4292c6', 100: '#08519c', 150: '#08306b'}
def save(fig, n): fig.savefig(f'S{n}.png', bbox_inches='tight'); fig.savefig(f'S{n}.pdf', bbox_inches='tight'); plt.close(fig)
for ext in ('png', 'pdf'): shutil.copy(f'F1.{ext}', f'S1.{ext}')
gm = Y.mean(0)
fig, axs = plt.subplots(2, 1, figsize=(6.8, 5.2))
for ax, (lo, hi) in zip(axs, ((350, 2500), (450, 800))):
    m = (wl >= lo) & (wl <= hi); ax.plot(wl[m], gm[m], '.', color='#c8c8c8', ms=1.2)
    qq = 0
    for (i, j, ok) in segs:
        if wl[j] < lo or wl[i] > hi: continue
        lam = wl[i:j + 1]; cf = np.polyfit(lam, gm[i:j + 1], 1)
        ax.plot(lam, np.polyval(cf, lam), color='#c0392b' if not ok else ('#1f5fa8' if qq % 2 == 0 else '#d9822b'), lw=1.2); qq += 1
        ax.axvline(wl[i], color='#e0e0e0', lw=.5, zorder=0)
    ax.set_xlim(lo, hi); ax.set_ylabel('Reflectance')
axs[0].set_title('(A) 350–2500 nm', loc='left', fontsize=9); axs[1].set_title('(B) Detail, 450–800 nm', loc='left', fontsize=9)
axs[1].set_xlabel('Wavelength (nm)'); fig.tight_layout(); save(fig, 2)

# S3 slope profiles
def steps(ax, vals, **kw):
    for q, (i, j, ok) in enumerate(lsegs): ax.plot([wl[i], wl[j]], [vals[q], vals[q]], **kw)
fig, axs = plt.subplots(2, 1, figsize=(6.8, 5), sharex=True)
for l in (0, 50, 100, 150): steps(axs[0], B[N == l].mean(0), color=NC[l], lw=1.6)
for w, ls in ((1, '-'), (0, '--')): steps(axs[1], B[Wt == w].mean(0), color='#333', lw=1.3, ls=ls)
for ax in axs: ax.axhline(0, color='k', lw=.5); ax.set_ylabel('Slope (reflectance per 100 nm)')
axs[0].set_title('(A) By nitrogen dose', loc='left', fontsize=9); axs[1].set_title('(B) By water regime', loc='left', fontsize=9)
axs[0].legend([Line2D([], [], color=NC[l], lw=1.6) for l in (0, 50, 100, 150)], [f'{l} kg N ha$^{{-1}}$' for l in (0, 50, 100, 150)], fontsize=7)
axs[1].legend([Line2D([], [], color='#333'), Line2D([], [], color='#333', ls='--')], ['Continuous irrigation (I)', 'Irrigation withheld (WI)'], fontsize=7)
axs[1].set_xlabel('Wavelength (nm)'); axs[1].set_xlim(350, 2500); fig.tight_layout(); save(fig, 3)

# S4 scree + parallel analysis
k = np.arange(1, 13)
fig, ax = plt.subplots(figsize=(4.6, 3.1))
ax.plot(k, ev[:12], 'o-', color='#1f5fa8', ms=4, lw=1.2, label='Observed eigenvalues')
ax.plot(k, q95[:12], 's--', color='#d9822b', ms=3.5, lw=1, label='95th percentile, permuted data')
for i in range(3): ax.text(k[i] + .25, ev[i], f'{100*R["pv"][i]:.1f}%', fontsize=7.5, va='center')
ax.set_xlabel('Component'); ax.set_ylabel('Eigenvalue'); ax.set_xticks(k); ax.legend(fontsize=7)
save(fig, 4)

# S5 score plots
mk = {1: 'o', 0: '^'}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
for ax, (i, j) in zip(axs, ((0, 1), (1, 2))):
    for l in (0, 50, 100, 150):
        for w in (1, 0):
            m = (N == l) & (Wt == w)
            ax.scatter(T[m, i], T[m, j], s=22, marker=mk[w], facecolor=NC[l] if w else 'white', edgecolor=NC[l], lw=1.1)
    for w, mm in ((1, 'P'), (0, 'X')):
        ax.scatter(T[Wt == w, i].mean(), T[Wt == w, j].mean(), s=90, marker=mm, color='#d9822b', edgecolor='k', lw=.6, zorder=5)
    ax.axhline(0, color='k', lw=.5); ax.axvline(0, color='k', lw=.5)
    ax.set_xlabel(f'PC{i+1} ({100*R["pv"][i]:.1f}%)'); ax.set_ylabel(f'PC{j+1} ({100*R["pv"][j]:.1f}%)')
axs[0].set_title('(A)', loc='left', fontsize=9); axs[1].set_title('(B)', loc='left', fontsize=9)
h = [Line2D([], [], marker='o', ls='', color=NC[l], ms=5) for l in (0, 50, 100, 150)] + \
    [Line2D([], [], marker='o', ls='', mfc='#777', mec='#777', ms=5), Line2D([], [], marker='^', ls='', mfc='white', mec='#777', ms=5),
     Line2D([], [], marker='P', ls='', color='#d9822b', mec='k', ms=8), Line2D([], [], marker='X', ls='', color='#d9822b', mec='k', ms=8)]
lab = [f'{l} kg N ha$^{{-1}}$' for l in (0, 50, 100, 150)] + ['I (filled)', 'WI (open)', 'Mean, I', 'Mean, WI']
fig.legend(h, lab, ncol=4, fontsize=7, loc='lower center', bbox_to_anchor=(.5, -.08))
fig.tight_layout(rect=(0, .06, 1, 1)); save(fig, 5)

# S6 loadings
fig, axs = plt.subplots(3, 1, figsize=(6.8, 6), sharex=True)
for c, ax in enumerate(axs):
    for q, (i, j, ok) in enumerate(lsegs):
        ax.fill_between([wl[i], wl[j]], 0, V[c, q], color='#1f5fa8' if V[c, q] > 0 else '#d9822b', alpha=.85, lw=0)
    ax.axhline(0, color='k', lw=.6); ax.axhline(1 / np.sqrt(V.shape[1]), color='#999', lw=.5, ls=':'); ax.axhline(-1 / np.sqrt(V.shape[1]), color='#999', lw=.5, ls=':')
    ax.set_ylabel('Loading'); ax.set_title(f'({"ABC"[c]}) PC{c+1} ({100*R["pv"][c]:.1f}%)', loc='left', fontsize=9)
axs[2].set_xlabel('Wavelength (nm)'); axs[2].set_xlim(350, 2500); fig.tight_layout(); save(fig, 6)

# S7 CV
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3), gridspec_kw={'width_ratios': [1, 1]})
mN = ['full', 'pls_slopes', 'pcs', 'pc1']; lN = ['PLS,\nfull spectrum', 'PLS,\nall slopes', 'Regression,\nretained PCs', 'Regression,\nN-related PC']
axs[0].bar(range(4), [R['cvN'][m]['rmse'] for m in mN], yerr=[R['cvN'][m]['sd'] for m in mN], color=['#bdbdbd', '#f3c08a', '#1f5fa8', '#9ab6d8'], width=.6, error_kw={'lw': .7, 'capsize': 2})
axs[0].set_xticks(range(4)); axs[0].set_xticklabels(lN, fontsize=7); axs[0].set_ylabel('RMSECV (kg N ha$^{-1}$)'); axs[0].set_title('(A) Nitrogen dose', loc='left', fontsize=9); axs[0].set_ylim(0, 55)
mW = ['full', 'pls_slopes', 'pcs', 'pcw']; lW = ['PLS-DA,\nfull spectrum', 'PLS-DA,\nall slopes', 'LDA,\nretained PCs', 'LDA,\nwater PCs']
axs[1].bar(range(4), [100 * R['cvW'][m]['acc'] for m in mW], yerr=[100 * R['cvW'][m]['sd'] for m in mW], color=['#bdbdbd', '#f3c08a', '#1f5fa8', '#9ab6d8'], width=.6, error_kw={'lw': .7, 'capsize': 2})
axs[1].axhline(50, color='k', lw=.7, ls=':'); axs[1].set_xticks(range(4)); axs[1].set_xticklabels(lW, fontsize=7)
axs[1].set_ylabel('Accuracy (%)'); axs[1].set_title('(B) Water regime', loc='left', fontsize=9); axs[1].set_ylim(0, 100)
fig.tight_layout(); save(fig, 7)
print('ok')
