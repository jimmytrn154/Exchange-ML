# Manuscript

Read [the current PDF](manuscript.pdf) and [revision tracker](revision_tracker.md). Edit `manuscript.tex`, `references.bib` and the table sources.

This directory contains the manuscript, its IEEE class, two LaTeX tables,
the three figure PDFs used in the text, and the build command:

```bash
# From the repository root
bash paper/build.sh
```

The build uses Tectonic's local cache and writes temporary files to `paper/build/`.
The build does not
regenerate figures or tables or run experiments. To select a compiler, set
`TECTONIC` to its executable path.

The build uses a populated Tectonic cache. For a first build with a new cache, run
`(cd paper && tectonic -o build manuscript.tex)` after creating `paper/build/`.
The figure and table checks below use Python with NumPy >= 2.0. To draw Figs. 2
and 3, also install Matplotlib and Pillow.

```bash
python scripts/paper_figures/check_tables.py
python scripts/paper_figures/aurc_check.py outputs/stage3_h1_v2
```

The first command checks the two tables against saved scores, risks and paired
intervals. The second prints the areas of the 12 ranking curves.

## Figures

Figures are regenerated from saved artifacts with the scripts in
`scripts/paper_figures/` (Times text, IEEE widths, shared palette in `style.py`):

| Figure | Script | Inputs |
|---|---|---|
| `fig1_concept.pdf` | `fig1_concept.py` | `outputs/paper_figures_v1/039_1.npz` (PENGWIN case 039 sacrum, written by `extract_concept_case.py`; reference labels only) |
| `fig2_evidence.pdf` | `fig2_evidence.py` | `outputs/stage3_h1_v2/` (development and held-out CSVs, curves recomputed with `aurc_check.py`) |
| `fig3_examples.pdf` | `fig3_examples.py` | E5 qualitative renderings and `heldout/scores.csv`; overlays recovered by `qualitative_masks.py` |

```bash
cd scripts/paper_figures
# Optional, only where the source volume exists.
# python fig1_concept.py ../../outputs/paper_figures_v1/039_1.npz ../../paper/figures/fig1_concept.pdf
python fig2_evidence.py ../../outputs/stage3_h1_v2 ../../paper/figures/fig2_evidence.pdf
python fig3_examples.py ../../outputs/stage3_h1_v2 ../../paper/figures/fig3_examples.pdf
```

Fig. 1 is unchanged. Its input volume is absent from this checkout. Fig. 2 uses
all 200 held-out bones. Fig. 3 reuses the original selected slices and recovers
overlays from E5 PNGs. The dashed contour is the recovered reference outline.
Native-resolution masks require access to the original predictions.

## Status

The 24 December 2026 build lists six VinUniversity authors on page 1 and
retains four technical pages plus acknowledgment and 20 references on page 5.
The [three Fig. 2a alternatives](fig2a_options.pdf) are for discussion.
The manuscript retains the paired plot. Dang Minh Pham Cao is the corresponding
author. All six authors share an email line. Confirm the addresses
inferred for authors 2–4 before submission. Confirmation of AI use and authorship,
reciprocal reviewer designation or exemption, and final author review remain
pending. No submission or publication has been performed.
