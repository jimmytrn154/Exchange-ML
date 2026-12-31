"""Fig. 1: coverage/grouping decomposition illustrated on a real fracture CT.

Input: a bone-cropped CT/label volume written by extract_concept_case.py
(PENGWIN case 039, sacrum; reference labels only). Controlled copies follow the
intervention families of the mechanism tests; terms are computed on the whole
3D bone with the definitions of Methods II-A.
Usage: python fig1_concept.py <case.npz> <out.pdf>
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

import style as S
import concept_interventions as ci

S.apply(font_size=8.1)
d = np.load(sys.argv[1], allow_pickle=False)
img, lab, sp = d['img'].astype(float), d['lab'].astype(int), d['spacing']
SLICE_Y = 43                       # coronal slice through all three fragments
copies = ci.interventions(lab, sp)
terms = {k: ci.terms(lab, m) for k, (m, _) in copies.items()}

# ---- 2D slice and crop -------------------------------------------------------
def sl(v):
    return v[:, SLICE_Y, :]

sx, sz = sp[0], sp[2]
ref2 = sl(lab)
zz, xx = np.where(ref2 > 0)
x0, x1 = max(xx.min() - 6, 0), min(xx.max() + 7, ref2.shape[1])
W_mm = (x1 - x0) * sx
ASPECT = 0.66                       # displayed height / width
nz = int(round(ASPECT * W_mm / sz))
zc = int(round((zz.min() + zz.max()) / 2)) + 8   # show more cranial context
z0 = int(np.clip(zc - nz // 2, 0, ref2.shape[0] - nz)); z1 = z0 + nz
crop = (slice(z0, z1), slice(x0, x1))
H_mm = nz * sz
extent = [0, W_mm, 0, H_mm]
ct = np.clip((sl(img)[crop] + 250) / 1500, 0, 1)

COLOR = {1: S.FRAG[0], 2: S.FRAG[1], 3: S.FRAG[2], 4: S.FRAG[3]}


def overlay(lab2, alpha=0.55):
    rgb = np.repeat(ct[..., None], 3, 2)
    for i, c in COLOR.items():
        m = lab2 == i
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(to_rgb(c))
    return rgb


def contours(ax, lab2, ids=None, **kw):
    ids = ids or [i for i in COLOR if (lab2 == i).any()]
    for i in ids:
        ax.contour((lab2 == i).astype(float), levels=[0.5], extent=extent,
                   origin='lower', **kw)


def show(ax, lab2):
    ax.imshow(overlay(lab2), extent=extent, origin='lower', interpolation='nearest')
    contours(ax, lab2, colors='white', linewidths=0.45)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

# Use one column per copy so that each score sits under its own CT slice.
names = [('merge', 'Merge'), ('split', 'Split'), ('removal', 'Removal'),
         ('boundary', 'Boundary shift')]
W, Hfig = S.TEXTWIDTH, 1.94
fig = plt.figure(figsize=(W, Hfig))
gap, group_gap = 0.045, 0.12
iw = (W - 2 * gap - 2 * group_gap) / 5
ih = iw * H_mm / W_mm
xs = np.array([0, iw + group_gap, 2 * iw + group_gap + gap,
               3 * iw + 2 * group_gap + gap, 4 * iw + 2 * group_gap + 2 * gap])
top = Hfig - 0.40
ref = ref2[crop]


def label(x, y, text, **kwargs):
    fig.text(x / W, y / Hfig, text, ha='center', va='center', color=S.INK, **kwargs)


def rule(left, right, y, color, width):
    fig.add_artist(plt.Line2D([left / W, right / W], [y / Hfig] * 2,
                              color=color, lw=width, solid_capstyle='butt'))


for first, title, color in [(1, 'Grouping changes only', S.C_GRP),
                            (3, 'Coverage changes only', S.C_COV)]:
    left, right = xs[first], xs[first + 1] + iw
    label((left + right) / 2, top + 0.31, title, weight='bold')
    rule(left, right, top + 0.22, color, 0.9)

for j, (key, title) in enumerate([('reference', 'Reference'), *names]):
    x = xs[j]
    ax = fig.add_axes([x / W, (top - ih) / Hfig, iw / W, ih / Hfig])
    label(x + iw / 2, top + 0.105, title, fontsize=8.5)
    if j < 2:
        label(x + 0.045, top + 0.105, 'ab'[j], weight='bold', fontsize=9)
    if j == 0:
        show(ax, ref)
        ax.plot([5, 35], [5, 5], color='white', lw=1.2, solid_capstyle='butt')
        ax.text(20, 7, '30 mm', color='white', ha='center', va='bottom')
        continue

    volume, info = copies[key]
    m2 = sl(volume)[crop]
    show(ax, m2)
    if key in ('merge', 'removal'):
        fid = info['merged' if key == 'merge' else 'removed']
        contours(ax, ref, ids=[fid], colors='white', linewidths=0.8,
                 linestyles=[(0, (2, 1.5))])
    elif key == 'boundary':
        rim = (ref > 0) & (m2 == 0)
        rgba = np.zeros(rim.shape + (4,))
        rgba[rim] = (1, 1, 1, 1)
        ax.imshow(rgba, extent=extent, origin='lower', interpolation='nearest')

# Whole-bone scores, with the same colour key as Fig. 2. Weight distinguishes
# nonzero terms even in monochrome.
rows = [('A', r'Coverage $A$', S.C_COV),
        ('wQvox', r'Grouping $wQ_{\rm vox}$', S.C_GRP),
        ('wQjoint', r'Grouping $wQ_{\rm joint}$', S.C_GRPJ)]
row_h = (top - ih - 0.045) / len(rows)
for i, (term, title, color) in enumerate(rows):
    y = (len(rows) - i - 0.5) * row_h
    rule(0.02, 0.17, y, color, 2.5)
    fig.text(0.24 / W, y / Hfig, title, va='center', color=S.INK)
    for x, (key, _) in zip(xs[1:], names):
        value = terms[key][term]
        zero = np.isclose(value, 0)
        label(x + iw / 2, y, '0' if zero else f'{value:.2f}',
              weight='normal' if zero else 'bold', fontsize=8.5)
    if i < len(rows) - 1:
        rule(0, W, y - row_h / 2, S.GRID, 0.5)

fig.savefig(sys.argv[2])
fig.savefig(sys.argv[2].replace('.pdf', '.png'), dpi=300)
print({k: {a: round(float(v), 3) for a, v in t.items()} for k, t in terms.items()})
