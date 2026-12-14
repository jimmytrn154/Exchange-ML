"""Paired development scores and held-out risk curves at IEEE column width.

Usage: python fig2_evidence.py <outputs/stage3_h1_v2> <out.pdf>
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import style as S
from aurc_check import load, curve, aurc

S.apply(font_size=8.1)
root, out = sys.argv[1:]
dev_keys, dev, _ = load('validation', root)
keys, scores, risks = load('heldout', root)
assert len(dev_keys) == 80 and len(keys) == 200
risk = [float(risks[k]['member_mean_merge_split']) for k in keys]

fig = plt.figure(figsize=(S.COLWIDTH, 2.09))
fig.text(0.008, 0.985, r'$\bf{a}$  Grouping share', va='top')
fig.text(0.411, 0.985, r'$\bf{b}$  Retained merge/split risk', va='top')

# Keep each bone's two observations paired and use the same jitter for both.
ax = fig.add_axes([0.116, 0.358, 0.25, 0.448])
jitter = np.random.default_rng(7).uniform(-0.14, 0.14, len(dev_keys))
shares = np.array([[100 * float(dev[k]['partition_share_v' + version])
                    for k in dev_keys] for version in ('1', '2')])
ax.plot(np.array([jitter, jitter + 1]), shares, color='#C9C9C9', lw=0.35, zorder=1)
for x, (values, color) in enumerate(zip(shares, (S.C_DVOX, S.C_DJNT))):
    ax.scatter(x + jitter, values, s=5, color=color, lw=0, alpha=0.85, zorder=2)
    median = np.median(values)
    ax.plot([x - 0.26, x + 0.26], [median, median], color=S.INK, lw=1.25)
    ax.text(x, 103, f'{median:.1f}%', ha='center', va='bottom')
ax.set(xlim=(-0.52, 1.52), ylim=(-3, 100))
ax.set_xticks([0, 1], [r'$D_{\rm vox}$', r'$D_{\rm joint}$'])
ax.set_yticks([0, 50, 100], ['0', '50', '100%'])
ax.tick_params(pad=2)
ax.tick_params(axis='x', length=0)
ax.spines['bottom'].set_visible(False)

# Plot all k=1,...,n. The area of the constant random curve starts at 1/n too.
ax = fig.add_axes([0.479, 0.358, 0.504, 0.512])
series = [
    ('partition_v1', r'$wQ_{\rm vox}$', S.C_GRP, '-'),
    ('fa_v2', r'$D_{\rm joint}$', S.C_DJNT, '-'),
    ('fa_v1', r'$D_{\rm vox}$', S.C_DVOX, (0, (3, 1.5))),
    ('presence', r'$A$', S.C_COV, '-'),
    (None, 'Random', S.C_RAND, (0, (1, 1.6))),
    ('mean_entropy', 'Entropy', S.C_ENT, '-'),
]
for key, label, color, style in series:
    values = [float(scores[k][key]) for k in keys] if key else np.zeros(len(keys))
    c, r = curve(values, risk)
    area = aurc(c, r)
    print(key or 'random', area)
    ax.plot(c, r, color=color, ls=style, lw=1.25 if key == 'partition_v1' else 1,
            label=f'{label}  {area:.3f}', zorder=3 if key else 2)
ax.set(xlim=(0, 1.01), ylim=(-0.02, 1))
ax.set_xticks([0, 0.5, 1], ['0', '0.5', '1'])
ax.set_yticks([0, 0.5, 1], ['0', '0.5', '1'])
ax.tick_params(pad=1.5)
ax.set_xlabel('Fraction retained', labelpad=0)
ax.grid(axis='y', color=S.GRID, lw=0.5)
ax.set_axisbelow(True)
ax.legend(loc='lower left', bbox_to_anchor=(0, 0, 1, 0.18),
          bbox_transform=fig.transFigure, ncol=3, mode='expand', borderaxespad=0,
          borderpad=0.15, handlelength=1.4, handletextpad=0.4, labelspacing=0.28)
fig.savefig(out)
fig.savefig(out.replace('.pdf', '.png'), dpi=300)
