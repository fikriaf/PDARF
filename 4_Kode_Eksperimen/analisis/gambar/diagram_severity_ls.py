"""Figure 3.6 - Proxy severity spectrum design, LANDSCAPE, grayscale.

Vector redraw of the raster fig_3_6_proxy_severity.png (1020 px), re-laid out
left-to-right, with the green/orange/red cluster colours replaced by three grey
tones (light -> dark = residual -> acute).

Cluster names follow the manuscript (Residual / Transitional / Acute) with the
original severity wording in parentheses, and the descriptors use entropy and
mean intensity, the features that actually separate the clusters.

Data flow (each arrow states what actually feeds what):
  * Boundary Zone is computed from the RESIDUAL cluster only - the Q1 (closest
    25%) subset measured by Mahalanobis distance to the D1 normal centroid.
  * Texture Progression Analysis is a per-cluster trend across the whole
    severity spectrum, so it is fed by ALL THREE clusters through a bus.
  * The severity spectrum is the end product, so it sits at the far right as a
    vertical axis that Validation & Integration points into.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dstyle import *
from matplotlib.patches import Polygon

W, H = 216.0, 88.0
fig, ax = canvas(W, H)

C1 = (2.0, 44.0)        # pipeline
C2 = (50.0, 110.0)      # three severity clusters
C3 = (116.0, 158.0)     # texture progression + boundary zone
C4 = (164.0, 188.0)     # validation & integration
C5 = (192.0, 214.0)     # severity spectrum (vertical)

# ── C1: pipeline ──────────────────────────────────────────────────────────
x0, x1 = C1
cx = (x0 + x1) / 2
b = headed(ax, x0, 68.0, x1, 84.0, "D3 Test Subset", hh=4.6, fs=7.8)
txt(ax, cx, (68.0 + b) / 2, "COVID-19 chest X-ray\n($n$ = 450)", fs=7.0)

b = headed(ax, x0, 42.0, x1, 62.0, "Radiomic Feature\nExtraction (21-D)", hh=8.0, fs=7.4)
txt(ax, cx, (42.0 + b) / 2,
    "16-bin histogram + 5 intensity\nstatistics (mean, std, median,\np25, p75);"
    " entropy, homogeneity", fs=6.3)

b = headed(ax, x0, 18.0, x1, 36.0, "K-Means Clustering\n(K = 3)", hh=8.0, fs=7.4)
txt(ax, cx, (18.0 + b) / 2, "Severity sub-clustering\non radiomic features", fs=6.8)

arrow(ax, (cx, 68.0), (cx, 62.0))
arrow(ax, (cx, 42.0), (cx, 36.0))

# ── C2: three severity clusters ───────────────────────────────────────────
x0, x1 = C2
clusters = [
    (62.0, 84.0, "Cluster: Acute (severe)", 2,
     ["Highest entropy", "Dense consolidation, fibrotic-like changes",
      "Architectural distortion"],
     "Severe / fibrotic-like proxy"),
    (38.0, 60.0, "Cluster: Transitional (moderate)", 1,
     ["Intermediate entropy", "Ground-glass opacities (GGO)",
      "Consolidation patterns"],
     "Transitional / active inflammatory phase"),
    (12.0, 34.0, "Cluster: Residual (mild)", 0,
     ["Lowest entropy, lowest mean intensity", "Patchy or subtle opacities",
      "Near-normal texture profile"],
     "Proxy residual candidate"),
]
cl_mid = []
for y0, y1, title, tone, items, foot in clusters:
    b = headed(ax, x0, y0, x1, y1, title, hh=4.4, fs=7.0,
               head=TONES[tone], fill=FILLS[tone])
    bullets(ax, x0 + 2.2, b - 1.2, items, fs=6.6, dy=2.6, wrap=38)
    line(ax, (x0 + 2.0, y0 + 4.2), (x1 - 2.0, y0 + 4.2), lw=0.6)
    txt(ax, (x0 + x1) / 2, y0 + 2.1, foot, fs=6.6, bold=True)
    cl_mid.append((y0 + y1) / 2)          # [acute, transitional, residual]

# K-Means -> the three clusters
bus1 = (C1[1] + C2[0]) / 2
line(ax, (C1[1], 27.0), (bus1, 27.0))
line(ax, (bus1, cl_mid[0]), (bus1, cl_mid[2]))
for m in cl_mid:
    arrow(ax, (bus1, m), (x0, m))

# ── C3: texture progression (all clusters) + boundary zone (residual) ─────
x0, x1 = C3

b = headed(ax, x0, 46.0, x1, 74.0, "Texture Progression\nAnalysis", hh=8.0, fs=7.4)
bullets(ax, x0 + 2.2, b - 1.4,
        ["Entropy vs homogeneity trajectory",
         "Per-cluster trend across the severity spectrum",
         "Radiological evolution pattern"], fs=6.6, dy=2.7, wrap=28)

b = headed(ax, x0, 14.0, x1, 42.0, "Boundary Zone (D3 → D1)", hh=4.4, fs=7.4)
bullets(ax, x0 + 2.2, b - 1.4,
        ["Mahalanobis distance to D1 centroid",
         "Q1 (closest 25%) of the Residual cluster",
         "Proxy mild-residual transition"], fs=6.6, dy=2.7, wrap=28)

# D1 normal centroid: the reference the boundary distance is measured against
box(ax, x0, 2.0, x0 + 26.0, 11.0, fill=ZONE, ls=(0, (3, 2)), lw=0.7)
txt(ax, x0 + 13.0, 6.5, "D1 Normal centroid\n(reference)", fs=6.6, italic=True)
arrow(ax, (x0 + 13.0, 11.0), (x0 + 13.0, 14.0), ls=(0, (2.5, 1.8)))

# all three clusters -> texture progression (bus at y >= 30, clear of the
# residual -> boundary arrow at y = 20)
bus2 = (C2[1] + C3[0]) / 2
for m in (cl_mid[0], cl_mid[1], 26.0):
    line(ax, (C2[1], m), (bus2, m))
line(ax, (bus2, 26.0), (bus2, cl_mid[0]))
arrow(ax, (bus2, 60.0), (x0, 60.0))

# residual cluster only -> boundary zone
arrow(ax, (C2[1], 20.0), (x0, 20.0))

# ── C4: validation & integration ──────────────────────────────────────────
x0, x1 = C4
b = headed(ax, x0, 26.0, x1, 62.0, "Validation &\nIntegration", hh=8.0, fs=7.2,
           head=EMPH, fill=TINT, lw=1.15)
bullets(ax, x0 + 1.6, b - 1.6,
        ["PCA visualization (D1 vs D3)", "Distributional boundary quantification",
         "Input to the PDARF severity-aware module"], fs=6.2, dy=2.6, wrap=15)
arrow(ax, (C3[1], 60.0), (x0, 52.0))
arrow(ax, (C3[1], 28.0), (x0, 36.0))

# ── C5: severity spectrum, vertical, far right ────────────────────────────
sx0, sx1 = C5
scx = (sx0 + sx1) / 2
segs = [("Normal (D1)", "#F4F4F4", INK), ("[Boundary]", "#DEDEDE", INK),
        ("Residual", "#BFBFBF", INK), ("Transitional", "#8F8F8F", INK),
        ("Acute (D3)", "#4F4F4F", "white")]          # bottom -> top
sy0, sy1 = 12.0, 76.0
cap = 6.0
sh = (sy1 - sy0) / len(segs)
ax.add_patch(Polygon([(scx, sy0 - cap), (sx0 - 1.6, sy0), (sx1 + 1.6, sy0)],
                     closed=True, fc=segs[0][1], ec=EDGE, lw=0.8, zorder=2))
ax.add_patch(Polygon([(scx, sy1 + cap), (sx0 - 1.6, sy1), (sx1 + 1.6, sy1)],
                     closed=True, fc=segs[-1][1], ec=EDGE, lw=0.8, zorder=2))
for i, (lab, fc, tc) in enumerate(segs):
    a = sy0 + i * sh
    sqbox(ax, sx0, a, sx1, a + sh, fill=fc, lw=0.8, z=2)
    txt(ax, scx, a + sh / 2, lab, fs=6.8, bold=True, color=tc, z=5)
arrow(ax, (C4[1], 44.0), (sx0, 44.0))

save(fig, "fig_3_6_proxy_severity")
print("aspect %.2f" % (W / H))
