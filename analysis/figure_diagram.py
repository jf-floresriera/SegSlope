import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
plt.rcParams.update({'font.family': 'DejaVu Serif', 'mathtext.fontset': 'dejavuserif', 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(7.4, 3.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis('off')
cD, cS, cS1, cS2, ink, mute = '#cfd8e3', '#e9b97a', '#8fb4d9', '#3e6fa3', '#1f1f1f', '#555555'
H, y0 = 14, 30
def matrix(x, wS, col, labS, name, dims, desc):
    wD = 2.6
    ax.add_patch(Rectangle((x, y0), wD, H, fc=cD, ec=ink, lw=.8))
    ax.add_patch(Rectangle((x + wD + .5, y0), wS, H, fc=col, ec=ink, lw=.8))
    ax.text(x + wD / 2, y0 + H / 2, r'$\mathbf{D}$', ha='center', va='center', fontsize=9.5)
    ax.text(x + wD + .5 + wS / 2, y0 + H / 2, labS, ha='center', va='center', fontsize=10.5, color='white' if col == cS2 else ink)
    cx = x + (wD + .5 + wS) / 2
    ax.text(cx, y0 + H + 6.3, name, ha='center', fontsize=11.5)
    ax.text(cx, y0 + H + 2.6, dims, ha='center', fontsize=7.6, color=mute)
    ax.text(cx, y0 - 3.4, desc, ha='center', fontsize=7.4, color=mute)
    return x + wD + .5 + wS
e1 = matrix(1, 21, cS, r'$\mathbf{S}$', r'$\mathcal{S}_A=\{\mathbf{D}:\mathbf{S}\}$', r'$n\times(2+G)=48\times 2153$', 'reflectance, every wavelength')
e2 = matrix(37, 9, cS1, r'$\mathbf{S}^{*}$', r'$\mathcal{S}_B=\{\mathbf{D}:\mathbf{S}^{*}\}$', r'$n\times(2+p)=48\times 39$', 'slope of each segment')
e3 = matrix(64, 6, cS2, r'$\mathbf{S}^{**}$', r'$\mathcal{S}_C=\{\mathbf{D}:\mathbf{S}^{**}\}$', r'$n\times(2+m)=48\times 5$', 'component scores')
def arrow(x1, x2):
    ax.add_patch(FancyArrowPatch((x1, y0 + H / 2), (x2, y0 + H / 2), arrowstyle='-|>', mutation_scale=12, lw=1.1, color=ink))
arrow(e1 + 1.5, 36); arrow(e2 + 1.5, 63); arrow(e3 + 1.5, 81)
ax.add_patch(FancyBboxPatch((82, y0 + 1.5), 16.5, H - 3, boxstyle='round,pad=0.3,rounding_size=1', fc='#f6f6f4', ec='#9a9a9a', lw=.7))
ax.text(90.25, y0 + H / 2, 'Factorial\ninference', ha='center', va='center', fontsize=8.6, weight='bold', linespacing=1.3)
def step(cx, title, lines):
    ax.text(cx, 21, title, ha='center', va='top', fontsize=7.8, weight='bold')
    for i, l in enumerate(lines): ax.text(cx, 17.2 - 3.0 * i, l, ha='center', va='top', fontsize=7.1)
step(31.3, 'Step 1', ['Bayesian credible band', 'optimal partition', 'slope per unit'])
step(57.5, 'Step 2', ['standardization', 'PCA', 'parallel analysis', 'loading stability'])
step(90.25, 'Step 3', ['PERMANOVA', 'PERMDISP', 'canonical analysis'])
for cx in (31.3, 57.5): ax.plot([cx, cx], [22.5, y0 + H / 2 - 1.2], color='#9a9a9a', lw=.7, ls=':')
ax.plot([90.25, 90.25], [22.5, y0 + 1.0], color='#9a9a9a', lw=.7, ls=':')
ax.text(50, 1.2, r'$\mathbf{D}$: design (nitrogen dose and water regime of each unit).   $G\gg n$ in $\mathcal{S}_A$;   $p<n$ in $\mathcal{S}_B$;   $m\ll p$ in $\mathcal{S}_C$.', ha='center', fontsize=7.8)
fig.savefig('figures/Figure_1.pdf', bbox_inches='tight'); fig.savefig('S0.png', dpi=300, bbox_inches='tight'); print('ok')
