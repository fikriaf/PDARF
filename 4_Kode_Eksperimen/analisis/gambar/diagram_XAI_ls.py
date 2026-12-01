"""Figure 3.7 - Multi-layer explainability (XAI) pipeline, LANDSCAPE, grayscale.

Same content, same drawing style and the same vector icons as diagram_XAI.py:
the style block, the drawing helpers and every icon function are executed
verbatim from that file (only the canvas size and the accent colour are
patched). Only the LAYOUT is re-flowed, so the figure is landscape and fits
the full text width.

Note on spacing: the landscape canvas is 196 units wide instead of 100, so one
canvas unit is 2.6 pt instead of 4.5 pt. Every vertical text offset is
therefore recomputed from the actual line height, not copied from the portrait
script.
"""
import os
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "diagram_XAI.py")
MARK = "# ================================================================ BANNER"

src = open(SRC, encoding="utf-8").read()
prefix = src.split(MARK)[0]

SUBS = [
    ("W, H = 100.0, 95.5", "W, H = 196.0, 102.0"),
    ("FIG_W = 6.3", "FIG_W = 7.1"),
    ('ACCENT = "#1B5566"', 'ACCENT = "#2A2A2A"'),      # grayscale only
    ('ACCENT_TINT = "#E4ECEE"', 'ACCENT_TINT = "#E2E2E2"'),
]
for a, b in SUBS:
    assert prefix.count(a) == 1, a
    prefix = prefix.replace(a, b)

ns = {}
exec(compile(prefix, SRC, "exec"), ns)
globals().update(ns)

W, H = 196.0, 102.0
XL, XR = 1.0, 195.0
HH = 5.6                          # header-strip height
UNIT_PT = 7.1 * 72 / W            # one canvas unit, in points


def lh(size):
    """Line height of `size`-pt text, in canvas units."""
    return size * 1.22 / UNIT_PT


# No title/subtitle banner inside the figure: the caption carries the title.

# ================================================================ ROW 1
R1_Y0, R1_Y1 = 76.0, 101.0
R1_TOP = R1_Y1 - HH               # top of the body area
AY = 84.0

# --- 1. Input
IN_X0, IN_X1 = XL, 40.0
box(IN_X0, R1_Y0, IN_X1, R1_Y1)
header(IN_X0, R1_TOP, IN_X1, R1_Y1, "1. INPUT")
text((IN_X0 + IN_X1) / 2, R1_TOP - 2.8, "Input CXR image", size=8,
     bounds=(IN_X0, R1_Y0, IN_X1, R1_TOP))
cxr((IN_X0 + IN_X1) / 2, R1_Y0 + 6.4, 11.0, 11.0)

# --- 2. Model
MD_X0, MD_X1 = 44.0, 88.0
box(MD_X0, R1_Y0, MD_X1, R1_Y1)
header(MD_X0, R1_TOP, MD_X1, R1_Y1, "2. MODEL")
text((MD_X0 + MD_X1) / 2, R1_TOP - 1.6,
     "Trained model\n(5 deep-learning architectures)", size=7.5, va="top", lsp=1.22,
     bounds=(MD_X0, R1_Y0, MD_X1, R1_TOP))
network((MD_X0 + MD_X1) / 2, R1_Y0 + 5.2, 10.5, 7.8)

# --- 3. XAI generation
XA_X0, XA_X1 = 92.0, XR
box(XA_X0, R1_Y0, XA_X1, R1_Y1)
header(XA_X0, R1_TOP, XA_X1, R1_Y1, "3. XAI GENERATION")
text((XA_X0 + XA_X1) / 2, R1_TOP - 2.0,
     "Generates explanation maps using 3 algorithms", size=7.5,
     bounds=(XA_X0, R1_Y0, XA_X1, R1_TOP))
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
        line((cx0, R1_Y0 + 1.0), (cx0, R1_TOP - 4.2), lw=0.5, color="#9A9A9A", z=1.5)
    text(ccx, R1_TOP - 5.6, name, size=7.5, bold=True,
         bounds=(cx0, R1_Y0, cx0 + col_w, R1_TOP))
    text(ccx, R1_TOP - 7.3, sub, size=7, va="top", lsp=1.22,
         bounds=(cx0, R1_Y0, cx0 + col_w, R1_TOP))
    icon(ccx, R1_Y0 + 3.4, 8.0, 4.6)

arrow((IN_X1, AY), (MD_X0, AY))
arrow((MD_X1, AY), (XA_X0, AY))

# ================================================================ ROW 2 (zones)
Z_Y0, Z_Y1 = 22.8, 73.0
Z_TOP = Z_Y1 - HH
BAR_Y = 74.6
ZA_X0, ZA_X1 = XL, 96.0
ZB_X0, ZB_X1 = 100.0, XR
ZA_CX = (ZA_X0 + ZA_X1) / 2
ZB_CX = (ZB_X0 + ZB_X1) / 2
XA_CX = (XA_X0 + XA_X1) / 2

line((XA_CX, R1_Y0), (XA_CX, BAR_Y))
line((ZA_CX, BAR_Y), (ZB_CX, BAR_Y))
arrow((ZA_CX, BAR_Y), (ZA_CX, Z_Y1))
arrow((ZB_CX, BAR_Y), (ZB_CX, Z_Y1))

st_top = 59.0
step_h, step_gap = 7.7, 1.5
st_bot = st_top - 3 * (step_h + step_gap) - step_h

# ---------------- Zone A
box(ZA_X0, Z_Y0, ZA_X1, Z_Y1, fill=ZONE)
header(ZA_X0, Z_TOP, ZA_X1, Z_Y1,
       "A. LOCALISATION VALIDATION / " + r"$\it{ANATOMICAL\ PLAUSIBILITY}$", size=7.5)
text(ZA_CX, Z_TOP - 1.3,
     "Assesses whether the model's attention lies within the lung area "
     "(not the location of the pathological lesion)", size=7, va="top", wrap=68,
     bounds=(ZA_X0, Z_Y0, ZA_X1, Z_TOP))

# steps column
ST_X0, ST_X1 = 3.0, 46.0
steps = [
    "Normalise the saliency map to the range [0,1]",
    "Relative threshold: 0.5 " + r"$\times$" + " maximum value",
    "Binary saliency mask",
    "Compare with the ground-truth lung mask",
]
for k, s in enumerate(steps):
    y1 = st_top - k * (step_h + step_gap)
    y0 = y1 - step_h
    box(ST_X0, y0, ST_X1, y1, fill="white")
    numeral(ST_X0 + 2.8, (y0 + y1) / 2, k + 1, r=1.5)
    if r"$\times$" in s:
        lines = "Relative threshold:\n0.5 " + r"$\times$" + " maximum value"
    else:
        lines = "\n".join(textwrap.wrap(s, 27))
    text(ST_X0 + 5.8, (y0 + y1) / 2, lines, size=7, ha="left",
         bounds=(ST_X0, y0, ST_X1, y1), lsp=1.22)
    if k < len(steps) - 1:
        arrow((ST_X0 + 2.8, y0), (ST_X0 + 2.8, y0 - step_gap), lw=0.6)

# localisation metrics (dashed box)
MA_X0, MA_X1 = 50.0, 94.0
MA_Y0, MA_Y1 = st_bot, st_top
box(MA_X0, MA_Y0, MA_X1, MA_Y1, fill="white", ls=(0, (3, 2)), lw=0.7, style="square")
mcx = (MA_X0 + MA_X1) / 2
header(mcx - 17.0, MA_Y1 - 1.4 - 3.2, mcx + 17.0, MA_Y1 - 1.4,
       "LOCALISATION METRICS", size=7, style="square")

ICON_X = MA_X0 + 3.4
TXT_X = MA_X0 + 7.4
metrics_a = [
    ("IoU", "(Intersection over Union)",
     "Measures overlap between saliency mask and lung mask", "venn"),
    ("JSD", "(Jensen-Shannon Divergence)",
     "Distributional divergence between the saliency map and the lung mask", "dist"),
]
ya = MA_Y1 - 1.4 - 3.2 - 0.5
for abbr, kind, desc, ic in metrics_a:
    text(TXT_X, ya, abbr, size=7.2, bold=True, ha="left", va="top",
         bounds=(MA_X0, MA_Y0, MA_X1, MA_Y1))
    text(TXT_X, ya - lh(7.2) - 0.3, kind, size=6.2, italic=True, ha="left", va="top",
         wrap=32, bounds=(MA_X0, MA_Y0, MA_X1, MA_Y1))
    n = len(textwrap.wrap(desc, 28))
    text(TXT_X, ya - lh(7.2) - lh(6.2) - 0.8, desc, size=6.5, ha="left", va="top",
         wrap=28, lsp=1.22, bounds=(MA_X0, MA_Y0, MA_X1, MA_Y1))
    if ic == "venn":
        venn(ICON_X, ya - 3.4, 1.7)
    else:
        dists(ICON_X, ya - 3.8, 5.4, 3.4)
    ya -= lh(7.2) + lh(6.2) + 0.8 + n * lh(6.5) + 1.2

# ---------------- Zone B
box(ZB_X0, Z_Y0, ZB_X1, Z_Y1, fill=ZONE)
header(ZB_X0, Z_TOP, ZB_X1, Z_Y1, "B. FAITHFULNESS VALIDATION", size=7.5)
text(ZB_CX, Z_TOP - 1.3,
     "Measures whether the pixels deemed important genuinely influence "
     "the model's prediction", size=7, va="top", wrap=68,
     bounds=(ZB_X0, Z_Y0, ZB_X1, Z_TOP))

TS_X0, TS_X1 = 102.0, 145.0
tests = [
    (1, "DELETION TEST", "Progressively removes the important pixels",
     ["full", "partial", "empty"]),
    (2, "INSERTION TEST", "Progressively adds the important pixels",
     ["empty", "partial", "full"]),
]
t_h = (st_top - st_bot - 1.4) / 2
for k, (n, title, desc, modes) in enumerate(tests):
    y1 = st_top - k * (t_h + 1.4)
    y0 = y1 - t_h
    box(TS_X0, y0, TS_X1, y1, fill="white")
    numeral(TS_X0 + 2.8, y1 - 3.2, n, r=1.5)
    tcx = (TS_X0 + TS_X1) / 2 + 1.8
    text(tcx, y1 - 3.2, title, size=7.5, bold=True,
         bounds=(TS_X0, y0, TS_X1, y1))
    text(tcx, y1 - 5.9, desc, size=6.9, va="top", wrap=32, lsp=1.22,
         bounds=(TS_X0, y0, TS_X1, y1))
    icy = y0 + 3.6
    gw = 5.2
    gxs = [TS_X0 + 8.4, (TS_X0 + TS_X1) / 2, TS_X1 - 8.4]
    for gx, m in zip(gxs, modes):
        if m == "partial":
            text(gx, icy, r"$\cdots$", size=9, bounds=(TS_X0, y0, TS_X1, y1))
        else:
            pixel_grid(gx, icy, gw, gw, m, seed=7 + k)
    arrow((gxs[0] + gw / 2 + 0.9, icy), (gxs[1] - 2.8, icy), lw=0.6)
    arrow((gxs[1] + 2.8, icy), (gxs[2] - gw / 2 - 0.9, icy), lw=0.6)

# faithfulness metrics (dashed box)
MB_X0, MB_X1 = 149.0, 193.0
MB_Y0, MB_Y1 = st_bot, st_top
box(MB_X0, MB_Y0, MB_X1, MB_Y1, fill="white", ls=(0, (3, 2)), lw=0.7, style="square")
mcx = (MB_X0 + MB_X1) / 2
header(mcx - 17.0, MB_Y1 - 1.4 - 3.2, mcx + 17.0, MB_Y1 - 1.4,
       "FAITHFULNESS METRICS", size=7, style="square")

ICON_XB = MB_X0 + 3.6
TXT_XB = MB_X0 + 8.0
metrics_b = [
    ("AUDC", "Deletion", "Area Under Deletion Curve", "Lower is more faithful", "del"),
    ("AUIC", "Insertion", "Area Under Insertion Curve", "Higher is more faithful", "ins"),
]
yb = MB_Y1 - 6.6
for abbr, kind, full, rule, ck in metrics_b:
    text(TXT_XB, yb, r"$\bf{" + abbr + r"}$ $\it{(" + kind + r")}$",
         size=7.4, ha="left", va="top", bounds=(MB_X0, MB_Y0, MB_X1, MB_Y1))
    text(TXT_XB, yb - lh(7.4) - 0.5, full, size=6.8, italic=True, ha="left",
         va="top", wrap=26, lsp=1.22, bounds=(MB_X0, MB_Y0, MB_X1, MB_Y1))
    text(TXT_XB, yb - lh(7.4) - lh(6.8) - 1.2, rule, size=7, ha="left", va="top",
         wrap=24, lsp=1.22, bounds=(MB_X0, MB_Y0, MB_X1, MB_Y1))
    curve(ICON_XB, yb - 4.6, 4.6, 5.2, ck)
    yb -= lh(7.4) + lh(6.8) + lh(7) + 4.8

# ================================================================ ROW 3 (notes)
NT_Y0, NT_Y1 = 14.2, 21.2
for (nx0, nx1), s in [((ZA_X0, ZA_X1),
                       "Measures the spatial agreement between the explanation and "
                       "the lung area as an anatomical reference."),
                      ((ZB_X0, ZB_X1),
                       "Assesses the consistency between XAI-important pixels and "
                       "changes in the model's prediction.")]:
    box(nx0, NT_Y0, nx1, NT_Y1, fill="white", ls=(0, (3, 2)), lw=0.7,
        style="square", z=2)
    text((nx0 + nx1) / 2, (NT_Y0 + NT_Y1) / 2, s, size=7, wrap=68, lsp=1.22,
         bounds=(nx0, NT_Y0, nx1, NT_Y1))
arrow((ZA_CX, Z_Y0), (ZA_CX, NT_Y1), lw=0.6, z=1.5)
arrow((ZB_CX, Z_Y0), (ZB_CX, NT_Y1), lw=0.6, z=1.5)

# ================================================================ ROW 4 (output)
OUT_Y0, OUT_Y1 = 1.0, 11.5
MERGE_Y = 13.2
OUT_X0, OUT_X1 = 52.0, 122.0
OUT_CX = (OUT_X0 + OUT_X1) / 2
line((ZA_CX, NT_Y0), (ZA_CX, MERGE_Y), lw=0.6, z=1.5)
line((ZB_CX, NT_Y0), (ZB_CX, MERGE_Y), lw=0.6, z=1.5)
line((ZA_CX, MERGE_Y), (ZB_CX, MERGE_Y), lw=0.6, z=1.5)
arrow((OUT_CX, MERGE_Y), (OUT_CX, OUT_Y1))

HD = 3.8
box(OUT_X0, OUT_Y0, OUT_X1, OUT_Y1, fill=ACCENT_TINT, edge=ACCENT, lw=1.1)
box(OUT_X0, OUT_Y1 - HD, OUT_X1, OUT_Y1, fill=ACCENT, edge=ACCENT, lw=1.1)
text(OUT_CX, OUT_Y1 - HD / 2 - 0.1, "XAI EVALUATION OUTPUT", size=8, bold=True,
     color="white", bounds=(OUT_X0, OUT_Y1 - HD, OUT_X1, OUT_Y1))
text(OUT_CX, (OUT_Y0 + OUT_Y1 - HD) / 2,
     "Anatomical plausibility + Faithfulness\nas PDARF reliability signals",
     size=7.5, bounds=(OUT_X0, OUT_Y0, OUT_X1, OUT_Y1 - HD), lsp=1.22)

# footnote
FN_X0, FN_X1 = 128.0, XR
box(FN_X0, OUT_Y0, FN_X1, OUT_Y1, fill="white", ls=(0, (3, 2)), lw=0.7, style="square")
fn = ("\u2022 IoU and JSD use the " + r"$\it{lung\ mask}$" + " as the\n"
      "   anatomical reference.\n"
      "\u2022 NOT the " + r"$\it{ground\ truth}$" + " of the lesion location.")
text(FN_X0 + 2.2, (OUT_Y0 + OUT_Y1) / 2, fn, size=6.6, ha="left", lsp=1.2,
     bounds=(FN_X0, OUT_Y0, FN_X1, OUT_Y1))

# ---------------------------------------------------------------- checks
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
inv = ax.transData.inverted()


def bbox(t):
    bb = t.get_window_extent(renderer)
    (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    return x0, y0, x1, y1


problems = 0
for t, (bx0, by0, bx1, by1), s in _checks:
    dx0, dy0, dx1, dy1 = bbox(t)
    tol = 0.15
    if dx0 < bx0 - tol or dx1 > bx1 + tol or dy0 < by0 - tol or dy1 > by1 + tol:
        problems += 1
        print("OVERFLOW: %r  text=(%.1f,%.1f)-(%.1f,%.1f)  box=(%.1f,%.1f)-(%.1f,%.1f)"
              % (s[:44], dx0, dy0, dx1, dy1, bx0, by0, bx1, by1))

# text-vs-text collision check (the portrait script did not have one)
boxes = [(bbox(t), s) for t, _b, s in _checks]
clashes = 0
for i in range(len(boxes)):
    (ax0, ay0, ax1, ay1), sa = boxes[i]
    for j in range(i + 1, len(boxes)):
        (bx0, by0, bx1, by1), sb = boxes[j]
        ox = min(ax1, bx1) - max(ax0, bx0)
        oy = min(ay1, by1) - max(ay0, by0)
        if ox > 0.4 and oy > 0.4:
            clashes += 1
            print("CLASH: %r <-> %r  (%.1f x %.1f)" % (sa[:34], sb[:34], ox, oy))
print("overflow problems:", problems, " text clashes:", clashes)

OUT = r"D:\UPJ\SEM 7\Dokumen TA\i Repo Karya Akhir Fikri\1_Naskah_Publikasi\figur-naskah\fig_3_7_XAI_pipeline"
fig.savefig(OUT + ".png", dpi=400, facecolor="white")
fig.savefig(OUT + ".pdf", facecolor="white")
print("saved  aspect %.2f" % (W / H))
