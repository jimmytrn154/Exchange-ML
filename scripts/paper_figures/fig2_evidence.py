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


def spread(ax, values):
    """Stack nearby dots sideways, keeping the measured percentages on the y-axis."""
    width, height = ax.get_window_extent().size * 72 / ax.figure.dpi
    # Space adjacent dots by their diameter in print (points).
    dx = 2.15 * np.ptp(ax.get_xlim()) / width
    dy = 2.15 * np.ptp(ax.get_ylim()) / height
    # Equal values share a position. Try the center, then alternate sides.
    levels, inverse = np.unique(values, return_inverse=True)
    slots = [0, *(side * i for i in range(1, len(levels)) for side in (1, -1))]
    offsets = np.zeros(len(levels))
    for i, level in enumerate(levels):
        occupied = set(offsets[:i][levels[:i] > level - dy])
        offsets[i] = next(slot for slot in slots if slot not in occupied)
    return offsets[inverse] * dx


S.apply(font_size=8.1)
root, out = sys.argv[1:]
dev_keys, dev, _ = load('validation', root)
keys, scores, risks = load('heldout', root)
assert len(dev_keys) == 80 and len(keys) == 200
risk = [float(risks[k]['member_mean_merge_split']) for k in keys]

fig = plt.figure(figsize=(S.COLWIDTH, 2.09))
fig.text(0.008, 0.985, r'$\bf{a}$  Grouping share', va='top')
fig.text(0.411, 0.985, r'$\bf{b}$  Retained merge/split risk', va='top')

# Paired grouping shares, in percent, for the same development bones.
shares = np.array([[100 * float(dev[k]['partition_share_v' + version])
                    for k in dev_keys] for version in ('1', '2')])
ax = fig.add_axes([0.105, 0.358, 0.27, 0.512])
ax.set(xlim=(-0.43, 1.43), ylim=(-2, 101))
ax.set_yticks([0, 50, 100], ['0', '50', '100%'])
ax.set_xticks([0, 1], [r'$D_{\rm vox}$', r'$D_{\rm joint}$'])
ax.tick_params(pad=1.5)
ax.tick_params(axis='x', length=0, pad=3.8)
ax.spines['bottom'].set_visible(False)
ax.grid(axis='y', color=S.GRID, lw=0.5)
ax.set_axisbelow(True)

# The 27 bones at zero on both axes coincide. Include all 80 in the medians.
positions = np.array([spread(ax, shares[0]), 1 + spread(ax, shares[1])])
nonzero = np.any(shares != 0, axis=0)
ax.plot(positions[:, nonzero], shares[:, nonzero], lw=0.36, color='#626D7A',
        alpha=0.23, zorder=1)
if not nonzero.all():
    ax.plot([0, 1], [0, 0], lw=0.55, color='#7F8996', zorder=1)
for x, (values, color) in enumerate(zip(shares, (S.C_DVOX, S.C_DJNT))):
    ax.scatter(positions[x, nonzero], values[nonzero], s=4.3, color=color,
               lw=0.16, edgecolors='white', zorder=2)
    if not nonzero.all():
        ax.scatter(x, 0, s=10, facecolors='white', edgecolors=color,
                   lw=0.85, clip_on=False, zorder=2)
    median = np.median(values)
    for stroke, width in [('white', 2.05), (S.INK, 1.1)]:
        ax.plot([x - 0.24, x + 0.24], [median, median], color=stroke, lw=width,
                solid_capstyle='round', zorder=3)
    label_color = np.array(matplotlib.colors.to_rgb(color)) * 0.82
    ax.text(x, -0.213, f'{median:.1f}%', transform=ax.get_xaxis_transform(),
            ha='center', va='center', fontweight='bold', color=label_color, fontsize=8.6)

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
