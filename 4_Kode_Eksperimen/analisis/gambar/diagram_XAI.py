"""Figure 3.7 - Multi-layer explainability (XAI) pipeline.

English vector redraw of the original Indonesian raster
(docx media image11.png, "Multi-layer explainability pipeline").
"""
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Ellipse,
                                Rectangle, Circle)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

EDGE = "#3D3D3D"
HEAD = "#3D3D3D"
BODY = "#F2F2F2"
ZONE = "#F7F7F7"
ACCENT = "#1B5566"
ACCENT_TINT = "#E4ECEE"
INK = "#111111"

W, H = 100.0, 95.5
FIG_W = 6.3
fig = plt.figure(figsize=(FIG_W, FIG_W * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.set_axis_off()

_checks = []  # (text artist, (x0, y0, x1, y1), label) for overflow verification


def box(x0, y0, x1, y1, fill="white", edge=EDGE, lw=0.8, style="round", ls="-", z=1):
    bs = "round,pad=0.02,rounding_size=0.8" if style == "round" else "square,pad=0"
    p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=bs,
                       fc=fill, ec=edge, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def text(x, y, s, size=7.5, bold=False, italic=False, color=INK, ha="center",
         va="center", wrap=None, bounds=None, z=5, lsp=1.15):
    if wrap:
        s = "\n".join(textwrap.wrap(s, wrap))
    t = ax.text(x, y, s, fontsize=size,
                fontweight="bold" if bold else "normal",
                fontstyle="italic" if italic else "normal",
                color=color, ha=ha, va=va, zorder=z, linespacing=lsp)
    if bounds is not None:
        _checks.append((t, bounds, s))
    return t


def arrow(p0, p1, lw=0.8, z=3, color=EDGE):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9,
                        color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=z)
    ax.add_patch(a)


def line(p0, p1, lw=0.8, z=3, color=EDGE, ls="-"):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], lw=lw, color=color, ls=ls,
            zorder=z, solid_capstyle="butt")


def header(x0, y0, x1, y1, label, size=8, fill=HEAD, edge=HEAD, style="round"):
    box(x0, y0, x1, y1, fill=fill, edge=edge, style=style, z=2)
    text((x0 + x1) / 2, (y0 + y1) / 2, label, size=size, bold=True, color="white",
         bounds=(x0, y0, x1, y1))


def numeral(cx, cy, n, r=1.15):
    ax.add_patch(Circle((cx, cy), r, fc=HEAD, ec=HEAD, zorder=4))
    ax.text(cx, cy - 0.05, str(n), fontsize=6.5, fontweight="bold", color="white",
            ha="center", va="center", zorder=5)


# ------------------------------------------------------------------ icons
def cxr(cx, cy, w, h):
    """Schematic chest-radiograph placeholder (vector)."""
    frame = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                           boxstyle="round,pad=0,rounding_size=0.4",
                           fc="#2A2A2A", ec="#3D3D3D", lw=0.5, zorder=2)
    ax.add_patch(frame)
    parts = [
        Ellipse((cx, cy - 0.1 * h), 0.92 * w, 0.95 * h, fc="#6E6E6E", ec="none", zorder=2.1),
        Ellipse((cx - 0.22 * w, cy + 0.02 * h), 0.36 * w, 0.62 * h, fc="#B9B9B9", ec="none", zorder=2.2),
        Ellipse((cx + 0.22 * w, cy + 0.02 * h), 0.36 * w, 0.62 * h, fc="#B9B9B9", ec="none", zorder=2.2),
        Rectangle((cx - 0.05 * w, cy - 0.42 * h), 0.10 * w, 0.84 * h, fc="#8C8C8C", ec="none", zorder=2.25),
        Ellipse((cx + 0.05 * w, cy - 0.16 * h), 0.30 * w, 0.30 * h, fc="#7A7A7A", ec="none", zorder=2.3),
        Ellipse((cx, cy - 0.52 * h), 0.95 * w, 0.30 * h, fc="#5A5A5A", ec="none", zorder=2.35),
    ]
    for p in parts:
        ax.add_patch(p)
        p.set_clip_path(frame)


def network(cx, cy, w, h):
    """Small three-layer node graph."""
    xs = [cx - w / 2, cx, cx + w / 2]
    layers = [[cy + h * 0.3, cy - h * 0.3],
              [cy + h * 0.42, cy, cy - h * 0.42],
              [cy + h * 0.3, cy - h * 0.3]]
    pts = [[(x, y) for y in ys] for x, ys in zip(xs, layers)]
    for a_layer, b_layer in zip(pts[:-1], pts[1:]):
        for (x0, y0) in a_layer:
            for (x1, y1) in b_layer:
                ax.plot([x0, x1], [y0, y1], lw=0.6, color="#555555", zorder=2)
    for k, layer in enumerate(pts):
        for (x, y) in layer:
            fc = "#7A7A7A" if k == 1 else "#2A2A2A"
            ax.add_patch(Circle((x, y), 0.85, fc=fc, ec="#2A2A2A", lw=0.5, zorder=2.5))


def heatmap(cx, cy, w, h):
    """Grad-CAM style saliency map: dark frame with two soft blobs."""
    frame = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                           boxstyle="round,pad=0,rounding_size=0.4",
                           fc="#2B2B2B", ec="#3D3D3D", lw=0.5, zorder=2)
    ax.add_patch(frame)
    for (bx, by, s) in [(cx - 0.22 * w, cy + 0.05 * h, 1.0), (cx + 0.24 * w, cy - 0.08 * h, 0.8)]:
        for k, (scale, shade) in enumerate([(1.0, "#5A5A5A"), (0.72, "#8A8A8A"),
                                           (0.46, "#BDBDBD"), (0.22, "#F0F0F0")]):
            e = Ellipse((bx, by), 0.46 * w * scale * s, 0.62 * h * scale * s,
                        fc=shade, ec="none", zorder=2.1 + 0.01 * k)
            ax.add_patch(e)
            e.set_clip_path(frame)


def superpixels(cx, cy, w, h, seed=3):
    """LIME style superpixel grid."""
    rng = np.random.default_rng(seed)
    n = 5
    cw, ch = w / n, h / n
    shades = ["#F2F2F2", "#C8C8C8", "#8E8E8E", "#4A4A4A"]
    for i in range(n):
        for j in range(n):
            if rng.random() < 0.3:
                continue
            shade = shades[rng.integers(0, len(shades))]
            ax.add_patch(Rectangle((cx - w / 2 + i * cw, cy - h / 2 + j * ch), cw, ch,
                                   fc=shade, ec="white", lw=0.3, zorder=2.1))


def bars(cx, cy, w, h):
    """SHAP style horizontal importance bars."""
    n = 5
    bh = h / n * 0.75
    gap = h / n
    lens = [1.0, 0.72, 0.5, 0.34, 0.2]
    shades = ["#2A2A2A", "#4A4A4A", "#6E6E6E", "#8E8E8E", "#B5B5B5"]
    for k, (ln, sh) in enumerate(zip(lens, shades)):
        y = cy + h / 2 - (k + 1) * gap + (gap - bh) / 2
        ax.add_patch(Rectangle((cx - w / 2, y), w * ln, bh, fc=sh, ec="none", zorder=2.1))
    ax.plot([cx - w / 2, cx - w / 2], [cy - h / 2, cy + h / 2], lw=0.6, color=EDGE, zorder=2.2)


def pixel_grid(cx, cy, w, h, mode, seed=5):
    """4x4 grid: 'full' = mostly dark, 'partial' = some removed, 'empty' = light."""
    rng = np.random.default_rng(seed)
    n = 4
    cw, ch = w / n, h / n
    for i in range(n):
        for j in range(n):
            r = rng.random()
            if mode == "full":
                shade = "#3A3A3A" if r < 0.7 else "#7A7A7A"
            elif mode == "partial":
                shade = "#3A3A3A" if r < 0.35 else ("#7A7A7A" if r < 0.5 else "#E6E6E6")
            else:
                shade = "#E6E6E6" if r < 0.8 else "#CFCFCF"
            ax.add_patch(Rectangle((cx - w / 2 + i * cw, cy - h / 2 + j * ch), cw, ch,
                                   fc=shade, ec="white", lw=0.3, zorder=2.1))
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc="none", ec=EDGE, lw=0.4, zorder=2.3))


def venn(cx, cy, r):
    a = Circle((cx - 0.55 * r, cy), r, fc="#D9D9D9", ec=EDGE, lw=0.6, zorder=2.1)
    b = Circle((cx + 0.55 * r, cy), r, fc="#D9D9D9", ec=EDGE, lw=0.6, zorder=2.1)
    ax.add_patch(a)
    ax.add_patch(b)
    inter = Circle((cx - 0.55 * r, cy), r, fc="#6E6E6E", ec="none", zorder=2.2)
    ax.add_patch(inter)
    inter.set_clip_path(b)


def dists(cx, cy, w, h):
    """Two overlapping bell curves (JSD)."""
    x = np.linspace(-1, 1, 80)
    for mu, sh, z in [(-0.25, "#9A9A9A", 2.1), (0.25, "#4A4A4A", 2.15)]:
        y = np.exp(-((x - mu) ** 2) / (2 * 0.18 ** 2))
        ax.fill_between(cx + x * w / 2, cy - h / 2, cy - h / 2 + y * h,
                        fc=sh, ec=EDGE, lw=0.5, alpha=0.75, zorder=z)
    ax.plot([cx - w / 2, cx + w / 2], [cy - h / 2, cy - h / 2], lw=0.5, color=EDGE, zorder=2.2)


def curve(cx, cy, w, h, kind):
    """Small deletion (descending) / insertion (ascending) curve with axes."""
    x0, y0 = cx - w / 2, cy - h / 2
    ax.plot([x0, x0, x0 + w], [y0 + h, y0, y0], lw=0.6, color=EDGE, zorder=2.1)
    t = np.linspace(0, 1, 60)
    if kind == "del":
        y = np.exp(-3.2 * t) * 0.9 + 0.05
    else:
        y = 1 - np.exp(-3.2 * t) * 0.9 - 0.05
    ax.plot(x0 + 0.06 * w + t * 0.9 * w, y0 + 0.08 * h + y * 0.85 * h,
            lw=0.8, color="#2A2A2A", zorder=2.2)


# ================================================================ BANNER
BN_Y0, BN_Y1 = 88.6, 94.7
box(0.8, BN_Y0, 99.2, BN_Y1, fill=HEAD, edge=HEAD, style="square", z=2)
text(50, BN_Y1 - 2.2, "MULTI-LAYER EXPLAINABILITY PIPELINE", size=10, bold=True,
     color="white", bounds=(0.8, BN_Y0, 99.2, BN_Y1))
text(50, BN_Y0 + 1.7, "Based on Lung Mask and Faithfulness", size=7.5,
     color="white", bounds=(0.8, BN_Y0, 99.2, BN_Y1))

# ================================================================ ROW 1
R1_Y0, R1_Y1 = 67.0, 86.7
HH = 3.2  # header height
AY = 72.0  # arrow y on row 1

# --- 1. Input
IN_X0, IN_X1 = 0.8, 23.5
box(IN_X0, R1_Y0, IN_X1, R1_Y1)
header(IN_X0, R1_Y1 - HH, IN_X1, R1_Y1, "1. INPUT")
text((IN_X0 + IN_X1) / 2, R1_Y1 - HH - 1.9, "Input CXR image", size=8,
     bounds=(IN_X0, R1_Y0, IN_X1, R1_Y1 - HH))
cxr((IN_X0 + IN_X1) / 2, R1_Y0 + 6.6, 10.5, 10.5)

# --- 2. Model
MD_X0, MD_X1 = 27.5, 51.5
box(MD_X0, R1_Y0, MD_X1, R1_Y1)
header(MD_X0, R1_Y1 - HH, MD_X1, R1_Y1, "2. MODEL")
text((MD_X0 + MD_X1) / 2, R1_Y1 - HH - 1.0,
     "Trained model\n(5 deep-learning\narchitectures)", size=7.5, va="top", lsp=1.12,
     bounds=(MD_X0, R1_Y0, MD_X1, R1_Y1 - HH))
network((MD_X0 + MD_X1) / 2, R1_Y0 + 4.9, 10.0, 7.4)

# --- 3. XAI generation
XA_X0, XA_X1 = 55.5, 99.2
box(XA_X0, R1_Y0, XA_X1, R1_Y1)
header(XA_X0, R1_Y1 - HH, XA_X1, R1_Y1, "3. XAI GENERATION")
text((XA_X0 + XA_X1) / 2, R1_Y1 - HH - 1.7,
     "Generates explanation maps using 3 algorithms", size=7.5,
     bounds=(XA_X0, R1_Y0, XA_X1, R1_Y1 - HH))
col_w = (XA_X1 - XA_X0) / 3
cols = [
    ("Grad-CAM", "(5 models)", heatmap),
    ("LIME", "(ResNet-50 &\nDenseNet-121)", superpixels),
    ("SHAP", "(ResNet-50 &\nDenseNet-121)", bars),
]
for k, (name, sub, icon) in enumerate(cols):
    cx0 = XA_X0 + k * col_w
    ccx = cx0 + col_w / 2
    if k > 0:
        line((cx0, R1_Y0 + 1.0), (cx0, R1_Y1 - HH - 3.4), lw=0.5, color="#9A9A9A", z=1.5)
    text(ccx, R1_Y1 - HH - 4.6, name, size=7.5, bold=True,
         bounds=(cx0, R1_Y0, cx0 + col_w, R1_Y1 - HH))
    text(ccx, R1_Y1 - HH - 5.9, sub, size=7, va="top", lsp=1.1,
         bounds=(cx0, R1_Y0, cx0 + col_w, R1_Y1 - HH))
    icon(ccx, R1_Y0 + 3.6, 6.6, 4.6)

# row-1 arrows
arrow((IN_X1, AY), (MD_X0, AY))
arrow((MD_X1, AY), (XA_X0, AY))

# ================================================================ ROW 2 (zones)
Z_Y0, Z_Y1 = 19.0, 62.5
ZA_X0, ZA_X1 = 0.8, 49.6
ZB_X0, ZB_X1 = 52.4, 99.2
ZA_CX = (ZA_X0 + ZA_X1) / 2
ZB_CX = (ZB_X0 + ZB_X1) / 2

# split connector from XAI box down to both zones
XA_CX = (XA_X0 + XA_X1) / 2
BAR_Y = 64.8
line((XA_CX, R1_Y0), (XA_CX, BAR_Y))
line((ZA_CX, BAR_Y), (XA_CX, BAR_Y))
arrow((ZA_CX, BAR_Y), (ZA_CX, Z_Y1))
arrow((ZB_CX, BAR_Y), (ZB_CX, Z_Y1))

# ---------------- Zone A
box(ZA_X0, Z_Y0, ZA_X1, Z_Y1, fill=ZONE)
header(ZA_X0, Z_Y1 - HH, ZA_X1, Z_Y1,
       "A. LOCALISATION VALIDATION / " + r"$\it{ANATOMICAL\ PLAUSIBILITY}$", size=6.7)
text(ZA_CX, Z_Y1 - HH - 0.8,
     "Assesses whether the model's attention lies within the lung area "
     "(not the location of the pathological lesion)", size=7, va="top", wrap=62,
     bounds=(ZA_X0, Z_Y0, ZA_X1, Z_Y1 - HH))

# steps column
ST_X0, ST_X1 = 2.0, 23.2
steps = [
    "Normalise the saliency map to the range [0,1]",
    "Relative threshold: 0.5 " + r"$\times$" + " maximum value",
    "Binary saliency mask",
    "Compare with the ground-truth lung mask",
]
step_h, step_gap = 6.4, 1.9
st_top = 53.0
for k, s in enumerate(steps):
    y1 = st_top - k * (step_h + step_gap)
    y0 = y1 - step_h
    box(ST_X0, y0, ST_X1, y1, fill="white")
    numeral(ST_X0 + 2.2, (y0 + y1) / 2, k + 1)
    if r"$\times$" in s:
        lines = "Relative threshold:\n0.5 " + r"$\times$" + " maximum value"
    else:
        lines = "\n".join(textwrap.wrap(s, 21))
    text(ST_X0 + 4.4, (y0 + y1) / 2, lines, size=7, ha="left",
         bounds=(ST_X0, y0, ST_X1, y1), lsp=1.15)
    if k < len(steps) - 1:
        arrow((ST_X0 + 2.2, y0), (ST_X0 + 2.2, y0 - step_gap), lw=0.6)
st_bot = st_top - 3 * (step_h + step_gap) - step_h

# localisation metrics (dashed box)
MA_X0, MA_X1 = 24.6, 48.6
MA_Y0, MA_Y1 = Z_Y0 + 2.0, st_top
box(MA_X0, MA_Y0, MA_X1, MA_Y1, fill="white", ls=(0, (3, 2)), lw=0.7, style="square")
mh_x0, mh_x1 = (MA_X0 + MA_X1) / 2 - 10.2, (MA_X0 + MA_X1) / 2 + 10.2
header(mh_x0, MA_Y1 - 1.3 - 2.6, mh_x1, MA_Y1 - 1.3, "LOCALISATION METRICS",
       size=7, style="square")

ICON_X = MA_X0 + 2.7
TXT_X = MA_X0 + 5.6
# IoU
y = MA_Y1 - 5.8
text(TXT_X, y, "IoU", size=7.5, bold=True, ha="left", va="top",
     bounds=(MA_X0, MA_Y0, MA_X1, MA_Y1))
text(TXT_X, y - 2.0, "(Intersection over Union)", size=6.8, italic=True, ha="left", va="top",
     bounds=(MA_X0, MA_Y0, MA_X1, MA_Y1))
text(TXT_X, y - 3.9, "Measures overlap between saliency mask and lung mask",
     size=7, ha="left", va="top", wrap=21, lsp=1.12,
     bounds=(MA_X0, MA_Y0, MA_X1, MA_Y1))
venn(ICON_X, y - 3.4, 1.3)
# JSD
y = MA_Y1 - 17.0
text(TXT_X, y, "JSD", size=7.5, bold=True, ha="left", va="top",
     bounds=(MA_X0, MA_Y0, MA_X1, MA_Y1))
text(TXT_X, y - 2.0, "(Jensen-Shannon\nDivergence)", size=6.8, italic=True, ha="left", va="top", lsp=1.1,
     bounds=(MA_X0, MA_Y0, MA_X1, MA_Y1))
text(TXT_X, y - 5.6, "Distributional divergence between the saliency map "
     "and the lung mask", size=7, ha="left", va="top", wrap=21, lsp=1.12,
     bounds=(MA_X0, MA_Y0, MA_X1, MA_Y1))
dists(ICON_X, y - 4.4, 4.8, 3.0)

# ---------------- Zone B
box(ZB_X0, Z_Y0, ZB_X1, Z_Y1, fill=ZONE)
header(ZB_X0, Z_Y1 - HH, ZB_X1, Z_Y1, "B. FAITHFULNESS VALIDATION", size=7.5)
text(ZB_CX, Z_Y1 - HH - 0.8,
     "Measures whether the pixels deemed important genuinely influence "
     "the model's prediction", size=7, va="top", wrap=62,
     bounds=(ZB_X0, Z_Y0, ZB_X1, Z_Y1 - HH))

TS_X0, TS_X1 = 53.6, 75.4
tests = [
    (1, "DELETION TEST", "Progressively removes the important pixels",
     ["full", "partial", "empty"]),
    (2, "INSERTION TEST", "Progressively adds the important pixels",
     ["empty", "partial", "full"]),
]
t_h = (st_top - MA_Y0 - 1.5) / 2
for k, (n, title, desc, modes) in enumerate(tests):
    y1 = st_top - k * (t_h + 1.5)
    y0 = y1 - t_h
    box(TS_X0, y0, TS_X1, y1, fill="white")
    numeral(TS_X0 + 2.2, y1 - 2.3, n)
    tcx = (TS_X0 + TS_X1) / 2 + 1.4
    text(tcx, y1 - 2.3, title, size=7.5, bold=True,
         bounds=(TS_X0, y0, TS_X1, y1))
    text(tcx, y1 - 4.2, desc, size=7, va="top", wrap=30, lsp=1.12,
         bounds=(TS_X0, y0, TS_X1, y1))
    # icon row
    icy = y0 + 4.0
    gw = 4.4
    gxs = [TS_X0 + 5.2, (TS_X0 + TS_X1) / 2, TS_X1 - 5.2]
    for gx, m in zip(gxs, modes):
        if m == "partial":
            text(gx, icy, r"$\cdots$", size=9, bounds=(TS_X0, y0, TS_X1, y1))
        else:
            pixel_grid(gx, icy, gw, gw, m, seed=7 + k)
    arrow((gxs[0] + gw / 2 + 0.6, icy), (gxs[1] - 2.2, icy), lw=0.6)
    arrow((gxs[1] + 2.2, icy), (gxs[2] - gw / 2 - 0.6, icy), lw=0.6)

# faithfulness metrics (dashed box)
MB_X0, MB_X1 = 76.8, 98.0
MB_Y0, MB_Y1 = Z_Y0 + 2.0, st_top
box(MB_X0, MB_Y0, MB_X1, MB_Y1, fill="white", ls=(0, (3, 2)), lw=0.7, style="square")
mh_x0, mh_x1 = (MB_X0 + MB_X1) / 2 - 10.2, (MB_X0 + MB_X1) / 2 + 10.2
header(mh_x0, MB_Y1 - 1.3 - 2.6, mh_x1, MB_Y1 - 1.3, "FAITHFULNESS METRICS",
       size=7, style="square")

ICON_XB = MB_X0 + 2.9
TXT_XB = MB_X0 + 5.8
metrics_b = [
    ("AUDC", "(Deletion)", "Area Under Deletion Curve", "Lower is more faithful", "del"),
    ("AUIC", "(Insertion)", "Area Under Insertion Curve", "Higher is more faithful", "ins"),
]
for k, (abbr, kind, full, rule, ck) in enumerate(metrics_b):
    y = MB_Y1 - 6.2 - k * 13.0
    text(TXT_XB, y, r"$\bf{" + abbr + r"}$ $\it{" + kind.replace(" ", r"\ ") + "}$",
         size=7.5, ha="left", va="top", bounds=(MB_X0, MB_Y0, MB_X1, MB_Y1))
    text(TXT_XB, y - 2.0, full, size=6.8, italic=True, ha="left", va="top", wrap=19,
         lsp=1.12, bounds=(MB_X0, MB_Y0, MB_X1, MB_Y1))
    text(TXT_XB, y - 5.6, rule, size=7, ha="left", va="top", wrap=18, lsp=1.12,
         bounds=(MB_X0, MB_Y0, MB_X1, MB_Y1))
    curve(ICON_XB, y - 4.2, 4.0, 4.2, ck)

# ================================================================ ROW 3 (notes)
NT_Y0, NT_Y1 = 12.8, 17.5
NA_X0, NA_X1 = 2.0, 48.4
NB_X0, NB_X1 = 53.6, 98.0
box(NA_X0, NT_Y0, NA_X1, NT_Y1, fill="white", ls=(0, (3, 2)), lw=0.7, style="square", z=2)
text((NA_X0 + NA_X1) / 2, (NT_Y0 + NT_Y1) / 2,
     "Measures the spatial agreement between the explanation and the lung area "
     "as an anatomical reference.", size=7, wrap=58, lsp=1.15,
     bounds=(NA_X0, NT_Y0, NA_X1, NT_Y1))
box(NB_X0, NT_Y0, NB_X1, NT_Y1, fill="white", ls=(0, (3, 2)), lw=0.7, style="square", z=2)
text((NB_X0 + NB_X1) / 2, (NT_Y0 + NT_Y1) / 2,
     "Assesses the consistency between XAI-important pixels and changes "
     "in the model's prediction.", size=7, wrap=56, lsp=1.15,
     bounds=(NB_X0, NT_Y0, NB_X1, NT_Y1))
# zone -> note: arrow-headed connectors that stop at the note box top edge
arrow((ZA_CX, Z_Y0), (ZA_CX, NT_Y1), lw=0.6, z=1.5)
arrow((ZB_CX, Z_Y0), (ZB_CX, NT_Y1), lw=0.6, z=1.5)

# ================================================================ ROW 4 (output)
OUT_X0, OUT_X1 = 30.0, 65.0
OUT_Y0, OUT_Y1 = 0.9, 9.5
OUT_CX = (OUT_X0 + OUT_X1) / 2
MERGE_Y = 11.1
# note -> merge bar: lines start at the note box bottom edge (behind the box)
line((ZA_CX, NT_Y0), (ZA_CX, MERGE_Y), lw=0.6, z=1.5)
line((ZB_CX, NT_Y0), (ZB_CX, MERGE_Y), lw=0.6, z=1.5)
line((ZA_CX, MERGE_Y), (ZB_CX, MERGE_Y), lw=0.6, z=1.5)
arrow((OUT_CX, MERGE_Y), (OUT_CX, OUT_Y1))

box(OUT_X0, OUT_Y0, OUT_X1, OUT_Y1, fill=ACCENT_TINT, edge=ACCENT, lw=1.1)
box(OUT_X0, OUT_Y1 - 3.0, OUT_X1, OUT_Y1, fill=ACCENT, edge=ACCENT, lw=1.1)
text(OUT_CX, OUT_Y1 - 1.5, "XAI EVALUATION OUTPUT", size=8, bold=True, color="white",
     bounds=(OUT_X0, OUT_Y1 - 3.0, OUT_X1, OUT_Y1))
text(OUT_CX, (OUT_Y0 + OUT_Y1 - 3.0) / 2,
     "Anatomical plausibility + Faithfulness\nas PDARF reliability signals",
     size=7.5, bounds=(OUT_X0, OUT_Y0, OUT_X1, OUT_Y1 - 3.0), lsp=1.3)

# footnote
FN_X0, FN_X1 = 67.5, 99.2
FN_Y0, FN_Y1 = 0.9, 9.5
box(FN_X0, FN_Y0, FN_X1, FN_Y1, fill="white", ls=(0, (3, 2)), lw=0.7, style="square")
fn = ("\u2022 IoU and JSD use the " + r"$\it{lung\ mask}$" + " as the\n   anatomical reference.\n"
      "\u2022 NOT the " + r"$\it{ground\ truth}$" + " of the\n   lesion location.")
text(FN_X0 + 1.4, (FN_Y0 + FN_Y1) / 2, fn, size=7, ha="left", lsp=1.2,
     bounds=(FN_X0, FN_Y0, FN_X1, FN_Y1))

# ---------------------------------------------------------------- overflow check
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
inv = ax.transData.inverted()
problems = 0
for t, (bx0, by0, bx1, by1), s in _checks:
    bb = t.get_window_extent(renderer)
    (dx0, dy0), (dx1, dy1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    tol = 0.15
    if dx0 < bx0 - tol or dx1 > bx1 + tol or dy0 < by0 - tol or dy1 > by1 + tol:
        problems += 1
        print("OVERFLOW: %r  text=(%.1f,%.1f)-(%.1f,%.1f)  box=(%.1f,%.1f)-(%.1f,%.1f)"
              % (s[:40], dx0, dy0, dx1, dy1, bx0, by0, bx1, by1))
print("overflow problems:", problems)

# report gap between zone subtitle bottom and the first step / metric boxes
for t, (bx0, by0, bx1, by1), s in _checks:
    if s.startswith("Assesses whether") or s.startswith("Measures whether"):
        bb = t.get_window_extent(renderer)
        (_, dy0), (_, dy1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        print("subtitle bottom y=%.2f  first box top y=%.2f  gap=%.2f" % (dy0, st_top, dy0 - st_top))

OUT = r"D:\UPJ\SEM 7\Dokumen TA\i Repo Karya Akhir Fikri\1_Naskah_Publikasi\figur-naskah\fig_3_7_XAI_pipeline"
fig.savefig(OUT + ".png", dpi=400, facecolor="white")
fig.savefig(OUT + ".pdf", facecolor="white")
print("saved", OUT + ".png / .pdf")
