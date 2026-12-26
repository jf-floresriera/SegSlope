"""Animations of the README, drawn from the output of SegSlope.

Usage: python docs/make_animations.py data.csv results
data.csv is the input of segslope; results is the folder written with --out. Needs numpy, matplotlib and ffmpeg.
"""
import csv, os, subprocess, sys, tempfile
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

data, res = sys.argv[1:3]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'img')
NAVY, TEAL, ORANGE, GREY, RED = '#0b2545', '#1d7874', '#e07a1f', '#9aa5b1', '#c0392b'
NC = {0: '#e07a1f', 50: '#7cc4bf', 100: '#1d7874', 150: '#0b2545'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52606d', 'axes.labelcolor': '#323f4b', 'xtick.color': '#52606d', 'ytick.color': '#52606d'})
rows = list(csv.reader(open(data))); wl = np.array(rows[0][2:], float)
N = np.array([float(r[0]) for r in rows[1:]]).astype(int); W = np.array([r[1] for r in rows[1:]])
Y = np.array([r[2:] for r in rows[1:]], float)
segs = [(float(r['first']), float(r['last']), r['linear'] == '1') for r in csv.DictReader(open(f'{res}/segments.csv'))]

def film(name, fig, draw, n, fps, hold):
    """Draws n frames, holds the last one, and writes name.gif and name.png (last frame)."""
    with tempfile.TemporaryDirectory() as d:
        for f in range(n):
            draw(f); fig.savefig(f'{d}/{f:04d}.png', dpi=100, facecolor='white')
        for k in range(hold): os.link(f'{d}/{n-1:04d}.png', f'{d}/{n+k:04d}.png')
        fig.savefig(f'{out}/{name}.png', dpi=200, facecolor='white')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', f'{d}/%04d.png', '-vf',
                        'split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none', '-loop', '0', f'{out}/{name}.gif'], check=True)
    plt.close(fig); print(name, os.path.getsize(f'{out}/{name}.gif') // 1024, 'KB')

# 1. The spectrum becomes segments, and each segment becomes a slope
m = Y.mean(0); fig, (a, b) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, height_ratios=(3, 2), layout='constrained')
a.plot(wl, m, color='#cbd2d9', lw=5, solid_capstyle='round'); a.set_ylabel('Reflectance'); b.set(ylabel='Slope per 100 nm', xlabel='Wavelength (nm)', xlim=(350, 2500))
fits = []
for lo, hi, ok in segs:
    q = (wl >= lo) & (wl <= hi); p = np.polyfit(wl[q], m[q], 1); fits.append((lo, hi, ok, p))
sl = [100 * p[0] for *_, p in fits]; b.set_ylim(min(sl) * 1.12, max(sl) * 1.12); b.axhline(0, color='#52606d', lw=.7)
cur = a.axvline(350, color=ORANGE, lw=1.2); txt = a.text(.985, .95, '', transform=a.transAxes, ha='right', va='top', color=NAVY, fontsize=13, fontweight='bold')
def draw(f):
    k = f
    if k < len(fits):
        lo, hi, ok, p = fits[k]; c = RED if not ok else (TEAL if k % 2 else NAVY)
        a.plot([lo, hi], np.polyval(p, [lo, hi]), color=c, lw=2.4, solid_capstyle='butt'); a.axvline(lo, color='#e4e7eb', lw=.8, zorder=0)
        if ok: b.fill_between([lo, hi], 0, 100 * p[0], color=c, alpha=.85, lw=0)
        cur.set_xdata([hi, hi]); lin = sum(s[2] for s in fits[:k + 1]); txt.set_text(f'{int(hi) - 349} wavelengths → {lin} slopes')
    else: cur.set_visible(False)
film('segmentation', fig, draw, len(fits) + 1, 6, 16)

# 2. Scores of the retained components, rotating
S = np.genfromtxt(f'{res}/scores.csv', delimiter=',', names=True); T = np.column_stack([S[c] for c in S.dtype.names if c.upper().startswith('PC')])[:, :3]
fig = plt.figure(figsize=(7.4, 5.6)); ax = fig.add_axes([0, .02, .8, .96], projection='3d'); first = sorted(set(W))[0]
for l in sorted(set(N)):
    for w, mk in ((first, 'o'), (sorted(set(W))[1], '^')):
        q = (N == l) & (W == w); ax.scatter(*T[q].T, s=46, marker=mk, color=NC[l], edgecolor='white', lw=.6, depthshade=False)
for l in sorted(set(N)): fig.text(.8, .72 - .05 * sorted(set(N)).index(l), f'● {l} kg N/ha', color=NC[l], fontsize=12, fontweight='bold')
fig.text(.8, .47, '● irrigated\n▲ water withheld', color='#323f4b', fontsize=11, va='top', linespacing=1.6)
ax.set(xlabel='PC1', ylabel='PC2', zlabel='PC3'); ax.set_box_aspect((1, 1, .8), zoom=.92)
for x in (ax.xaxis, ax.yaxis, ax.zaxis): x.set_pane_color((.97, .98, .98, 1)); x._axinfo['grid'].update(color='#dfe4e8', linewidth=.6)
film('scores', fig, lambda f: ax.view_init(20, -60 + 360 * f / 72), 72, 12, 0)

# 3. Restricted permutation test: null distribution of the pseudo-F of each main effect
r = np.random.default_rng(2026); NP = 4000
def F(lab, other):
    g = T.mean(0); ss = lambda k: sum((k == v).sum() * ((T[k == v].mean(0) - g) ** 2).sum() for v in np.unique(k)); cell = np.unique(np.c_[lab, other], axis=0, return_inverse=True)[1].ravel()
    e = ((T - g) ** 2).sum() - ss(cell); return (ss(lab) / (len(np.unique(lab)) - 1)) / (e / (len(T) - len(np.unique(cell))))
w = np.unique(W, return_inverse=True)[1]; null = {}
for name, lab, other in (('Nitrogen', N, w), ('Water', w, N)):
    v = []
    for _ in range(NP):
        p = lab.copy()
        for o in np.unique(other): i = np.where(other == o)[0]; p[i] = r.permutation(p[i])
        v.append(F(p, other))
    null[name] = (F(lab, other), np.array(v))
fig, axs = plt.subplots(1, 2, figsize=(9, 3.7), layout='constrained'); steps = np.unique(np.geomspace(10, NP, 45).astype(int))
def draw(f):
    n = steps[f]
    for ax, (name, (obs, v)) in zip(axs, null.items()):
        ax.clear(); hi = obs * 1.12; ax.hist(v[:n], bins=np.linspace(0, hi, 45), color=GREY, density=True)
        ax.axvline(obs, color=ORANGE, lw=2.4); ax.text(obs * .985, .96, f'observed\nF = {obs:.1f}', transform=ax.get_xaxis_transform(), ha='right', va='top', color=ORANGE, fontweight='bold')
        ax.set(xlim=(0, hi), xlabel='pseudo-F with permuted labels', yticks=[]); ax.set_title(f'{name}: {n} permutations', loc='left', color=NAVY, fontsize=12, fontweight='bold'); ax.spines['left'].set_visible(False)
film('permutation', fig, draw, len(steps), 10, 22)
