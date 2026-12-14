"""Fig. 3: two held-out bones where the two components disagree.

Rows: the E5 qualitative selections 'partition_detects_structure' (176/right hip)
and 'presence_detects_missing' (160/sacrum), selected by the E5 rule, not by hand.
Overlays are recovered from the saved E5 renderings (qualitative_masks.py); scores
and ranks come from heldout/scores.csv.
Usage: python fig3_examples.py <outputs/stage3_h1_v2> <out.pdf>
"""
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

import style as S
import qualitative_masks as Q

S.apply(font_size=8.1)
root, out = sys.argv[1], sys.argv[2]
fig_dir = f'{root}/e5_supplement_v1/figures'
scores = list(csv.DictReader(open(f'{root}/heldout/scores.csv')))


def rank(case, bone, key):
    v = {(r['case_id'], r['bone']): float(r[key]) for r in scores}
    x = v[(case, bone)]
    return 1 + sum(o > x for o in v.values()), len(v), x

ROWS = [
    dict(png='qualitative_partition_detects_structure.png', y=636, case='176',
         bone='right_hip', crop=(slice(0, 470), slice(170, 594)),
         label='Right hip'),
    dict(png='qualitative_presence_detects_missing.png', y=638, case='160',
         bone='sacrum', crop=(slice(70, 450), slice(0, 594)),
         label='Sacrum'),
]
COLS = ['Reference', 'Member 1', 'Member 2', 'Member 3']
# Display labels are independent of the score palette.
CLASS_COLOR = {1: '#E0649B', 2: '#B6F7DC', 3: '#FAF1BD'}

data = []
for r in ROWS:
    ct, maps, names, _ = Q.recover(f'{fig_dir}/{r["png"]}', r['y'])
    ct = ct[r['crop']]
    maps = [m[r['crop']] for m in maps]
    data.append((ct, maps))

W = S.COLWIDTH
left, gap, right = 0.17, 0.029, 0.01
pw = (W - left - right - 3 * gap) / 4
heights = [pw * d[0].shape[0] / d[0].shape[1] for d in data]
txt_h, title_h = 0.19, 0.18
Hfig = title_h + sum(heights) + 2 * txt_h
fig = plt.figure(figsize=(W, Hfig))


def render(ax, ct, lab, reference):
    rgb = np.repeat(ct[..., None], 3, 2)
    for k, c in CLASS_COLOR.items():
        m = lab == k
        rgb[m] = 0.45 * rgb[m] + 0.55 * np.array(to_rgb(c))
    ax.imshow(rgb, interpolation='lanczos')
    for k in CLASS_COLOR:
        if (lab == k).any():
            ax.contour((lab == k).astype(float), levels=[0.5], colors='white',
                       linewidths=0.4)
    if reference is not None:
        # Outline the same reference on all three sacrum predictions.
        ax.contour((reference > 0).astype(float), levels=[0.5], colors='#FFEF69',
                   linewidths=0.75, linestyles=[(0, (2.5, 1.8))])
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

y = Hfig - title_h
for i, (r, (ct, maps), h) in enumerate(zip(ROWS, data, heights)):
    y -= h
    for j, lab in enumerate(maps):
        ax = fig.add_axes([(left + j * (pw + gap)) / W, y / Hfig, pw / W, h / Hfig])
        render(ax, ct, lab, maps[0] if i == 1 and j > 0 else None)
        if i == 0:
            ax.set_title(COLS[j], pad=2.5)
    fig.text(0.075 / W, (y + h / 2) / Hfig, f'$\\bf{{{"ab"[i]}}}$  {r["label"]}',
             rotation=90, ha='center', va='center')
    ra = rank(r['case'], r['bone'], 'presence')
    rq = rank(r['case'], r['bone'], 'partition_v2')
    re = rank(r['case'], r['bone'], 'mean_entropy')
    grouping_rank = 'tied last' if rq[2] == 0 else str(rq[0])
    line = (f'Ranks:   $A$  {ra[0]}       '
            f'$wQ_{{\\rm joint}}$  {grouping_rank}       '
            f'Entropy  {re[0]}')
    fig.text(0.52, (y - 0.027) / Hfig, line, ha='center', va='top', color=S.INK)
    print(r['case'], r['bone'], 'A', ra, 'wQj', rq, 'entropy', re)
    y -= txt_h

fig.savefig(out)
fig.savefig(out.replace('.pdf', '.png'), dpi=300)
