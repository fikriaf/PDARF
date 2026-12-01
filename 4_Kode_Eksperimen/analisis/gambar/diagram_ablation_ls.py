"""Figure 3.2 - Three-condition ablation study, LANDSCAPE, grayscale.

Vector redraw of the raster fig_3_2_ablation_flow.png (877 px) with the same
content and reading order, re-laid out left-to-right.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dstyle import *

W, H = 172.0, 66.0
fig, ax = canvas(W, H)

C1 = (2.0, 36.0)      # source data + sampling strategy
C2 = (43.0, 95.0)     # three scenarios
C3 = (102.0, 128.0)   # training
C4 = (134.0, 170.0)   # evaluation + significance

# ── C1: Source Data -> Sampling Strategy ──────────────────────────────────
x0, x1 = C1
sd_y0, sd_y1 = 44.0, 60.0
box(ax, x0, sd_y0, x1, sd_y1)
txt(ax, (x0 + x1) / 2, sd_y1 - 4.4, "Source Data", fs=8.6, bold=True)
txt(ax, (x0 + x1) / 2, sd_y1 - 10.4, "D1–D3\n3,000 images / domain", fs=7.4)

ss_y0, ss_y1 = 26.0, 37.0
box(ax, x0 + 3.0, ss_y0, x1 - 3.0, ss_y1)
txt(ax, (x0 + x1) / 2, (ss_y0 + ss_y1) / 2, "Sampling Strategy", fs=8.2, bold=True)
arrow(ax, ((x0 + x1) / 2, sd_y0), ((x0 + x1) / 2, ss_y1))

# ── C2: three scenarios stacked ───────────────────────────────────────────
x0, x1 = C2
rows = [
    (46.0, 62.0, "SCENARIO A", "Random Sampling", "No stratification (70/15/15)", "Baseline (worst case)"),
    (25.5, 41.5, "SCENARIO B", "Stratified Random Sampling", "Class-balanced per domain", "Control (class only)"),
    (5.0, 21.0, "SCENARIO C", "K-Means Radiomic Sampling", "Feature-aware radiomic-balanced", "Full PDARF (proposed)"),
]
mids = []
for i, (y0, y1, tag, name, desc, role) in enumerate(rows):
    fill = TINT if tag.endswith("C") else "white"
    lw = 1.15 if tag.endswith("C") else 0.8
    box(ax, x0, y0, x1, y1, fill=fill, lw=lw)
    cx = (x0 + x1) / 2
    txt(ax, cx, y1 - 3.6, tag, fs=8.4, bold=True)
    txt(ax, cx, y1 - 7.8, name, fs=7.8, bold=True)
    txt(ax, cx, y1 - 11.4, desc, fs=7.2)
    txt(ax, cx, y0 + 2.6, role, fs=7.2, italic=True)
    mids.append((y0 + y1) / 2)

# sampling strategy -> scenario bus (leaves from the right edge, never crosses a box)
bus_x = 39.5
ss_mid = (ss_y0 + ss_y1) / 2
line(ax, (C1[1] - 3.0, ss_mid), (bus_x, ss_mid))
line(ax, (bus_x, mids[0]), (bus_x, mids[2]))
for m in mids:
    arrow(ax, (bus_x, m), (x0, m))

# ── C3: training (single box, centre) ─────────────────────────────────────
x0, x1 = C3
tr_y0, tr_y1 = 24.0, 43.0
box(ax, x0, tr_y0, x1, tr_y1)
txt(ax, (x0 + x1) / 2, tr_y1 - 4.6, "Train ResNet-50\nper Scenario", fs=8.2, bold=True)
txt(ax, (x0 + x1) / 2, tr_y0 + 4.6, "Representative\nablation model", fs=7.2)

# scenarios -> training bus
bus2 = (C2[1] + C3[0]) / 2
tr_mid = (tr_y0 + tr_y1) / 2
for m in mids:
    line(ax, (C2[1], m), (bus2, m))
line(ax, (bus2, mids[0]), (bus2, mids[2]))
arrow(ax, (bus2, tr_mid), (x0, tr_mid))

# ── C4: evaluation -> statistical significance ────────────────────────────
x0, x1 = C4
ev_y0, ev_y1 = 34.0, 62.0
body = headed(ax, x0, ev_y0, x1, ev_y1, "Evaluation on Test Sets", hh=4.6, fs=8.0)
txt(ax, (x0 + x1) / 2, (ev_y0 + body) / 2,
    "Source F1 (D1–D3)\nD4 COVID-positive F1\nDomain Drop\nBootstrap 95% CI\nECE", fs=7.2)

st_y0, st_y1 = 8.0, 28.0
body2 = headed(ax, x0, st_y0, x1, st_y1, "Statistical Significance", hh=4.6, fs=8.0,
               head=EMPH, fill=TINT, lw=1.15)
txt(ax, (x0 + x1) / 2, (st_y0 + body2) / 2,
    "Permutation test ($n$ = 1,000)\nA vs B vs C", fs=7.4)

arrow(ax, (C3[1], tr_mid), (x0, (ev_y0 + ev_y1) / 2))
arrow(ax, ((x0 + x1) / 2, ev_y0), ((x0 + x1) / 2, st_y1))

# ── dashed side notes (kept from the original) ────────────────────────────
for (a, b, c, d), s in [((2.0, 6.0, 36.0, 19.0), "Equal data volume across scenarios"),
                        ((102.0, 6.0, 128.0, 19.0), "Ablation isolates sampling effect")]:
    box(ax, a, b, c, d, fill=ZONE, ls=(0, (3, 2)), lw=0.7)
    txt(ax, (a + c) / 2, (b + d) / 2, s, fs=7.0, italic=True, wrap=17)

save(fig, "fig_3_2_ablation_flow")
print("aspect %.2f" % (W / H))
