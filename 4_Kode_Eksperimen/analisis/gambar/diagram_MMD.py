"""
Fig. 3.5 - Technical scheme of Maximum Mean Discrepancy (MMD) on deep features.
English vector redraw of the original Indonesian raster figure.

Outputs:
  ITJRD_PDARF/figures/fig_3_5_MMD_scheme.png (dpi 400)
  ITJRD_PDARF/figures/fig_3_5_MMD_scheme.pdf
"""
import os
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle, ConnectionPatch

# ----------------------------------------------------------------------------
# style
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

EDGE = "#3D3D3D"
HEAD = "#3D3D3D"
BODY = "#FFFFFF"
BODY2 = "#F2F2F2"
ZONE = "#F7F7F7"
ACCENT = "#1B5566"
LW = 0.8
FS = 7.0          # body text
FS_H = 8.0        # header text
FS_S = 6.0        # small labels inside mini-diagrams

W_IN = 6.3
H = 83.7                           # data height (0..H), width 0..100
FIG_H = W_IN * H / 100.0
PT_PER_UNIT = W_IN * 72.0 / 100.0  # points per data unit

OUT_DIR = r"D:\UPJ\SEM 7\Dokumen TA\i Repo Karya Akhir Fikri\1_Naskah_Publikasi\figur-naskah"
os.makedirs(OUT_DIR, exist_ok=True)

fig, ax = plt.subplots(figsize=(W_IN, FIG_H))
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 100)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.set_axis_off()

TEXTS = []  # (text artist, (x0, t0, w, h)) for overflow checking


def T(t):
    """convert 'from-top' coordinate to axes y."""
    return H - t


def wrap(s, width_units, fs=FS, factor=0.56):
    """wrap string so it fits width_units at font size fs."""
    n = max(4, int(width_units * PT_PER_UNIT / (fs * factor)))
    out = []
    for para in s.split("\n"):
        out.extend(textwrap.wrap(para, n) or [""])
    return "\n".join(out)


def rect(x, t, w, h, fc=BODY, ec=EDGE, ls="-", lw=LW, style="square", z=1):
    if style == "round":
        p = FancyBboxPatch((x, T(t + h)), w, h,
                           boxstyle="round,pad=0.02,rounding_size=0.6",
                           fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    else:
        p = FancyBboxPatch((x, T(t + h)), w, h, boxstyle="square,pad=0",
                           fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def text(x, t, s, fs=FS, weight="normal", ha="center", va="center",
         color="#111111", box=None, z=5, style="normal"):
    a = ax.text(x, T(t), s, fontsize=fs, fontweight=weight, ha=ha, va=va,
                color=color, zorder=z, linespacing=1.15, fontstyle=style)
    if box is not None:
        TEXTS.append((a, box))
    return a


def header_box(x, t, w, h, hh, title, body_fc=BODY, head_fc=HEAD, z=1,
               title_color="white", fs=FS_H, zone=False):
    """box with dark header strip; returns body region (x, t_body, w, h_body)."""
    ls = (0, (3, 2)) if zone else "-"
    if "\n" in title:
        hh = hh + 2.2
    rect(x, t, w, h, fc=body_fc, ls=ls, z=z)
    rect(x, t, w, hh, fc=head_fc, z=z + 1)
    text(x + w / 2, t + hh / 2, title, fs=fs, weight="bold", color=title_color,
         box=(x, t, w, hh), z=z + 2)
    return (x, t + hh, w, h - hh)


def arrow(p0, p1, ms=9, lw=LW, z=4, color=EDGE, shrinkA=0, shrinkB=0):
    a = FancyArrowPatch((p0[0], T(p0[1])), (p1[0], T(p1[1])),
                        arrowstyle="-|>", mutation_scale=ms, lw=lw,
                        color=color, shrinkA=shrinkA, shrinkB=shrinkB, zorder=z)
    ax.add_patch(a)
    return a


def elbow(p0, p1, angleA=90, angleB=0, ms=9, lw=LW, z=4):
    c = ConnectionPatch((p0[0], T(p0[1])), (p1[0], T(p1[1])), "data", "data",
                        arrowstyle="-|>", mutation_scale=ms, lw=lw, color=EDGE,
                        connectionstyle=f"angle,angleA={angleA},angleB={angleB},rad=0",
                        zorder=z)
    ax.add_patch(c)
    return c


def line(p0, p1, lw=LW, z=3, color=EDGE):
    ax.plot([p0[0], p1[0]], [T(p0[1]), T(p1[1])], color=color, lw=lw,
            zorder=z, solid_capstyle="butt")


# ----------------------------------------------------------------------------
# 1. Input domain pair (zone)
# ----------------------------------------------------------------------------
z_t, z_h, hh = 1.0, 13.0, 3.2
bx, bt, bw, bh = header_box(1, z_t, 98, z_h, hh, "Input Domain Pair",
                            body_fc=ZONE, zone=True)

pb = (3.0, 4.8, 45.0, 7.8)      # Domain P box
qb = (52.0, 4.8, 45.0, 7.8)     # Domain Q box
for (x, t, w, h), title, body in [
    (pb, "Domain P", "Samples from the source domain (P)\n($n_p$ samples)"),
    (qb, "Domain Q", "Samples from the target domain (Q)\n($n_q$ samples)"),
]:
    rect(x, t, w, h, fc=BODY, style="round")
    text(x + w / 2, t + 1.9, title, fs=FS_H, weight="bold", box=(x, t, w, h))
    text(x + w / 2, t + 5.2, body, fs=FS, box=(x, t, w, h))

# connectors from P and Q -> merge into one bus -> single arrow straight down
# to the centre of the processing row (as in the original figure)
zone_bottom = z_t + z_h
bus_t = 16.3
px, qx = pb[0] + pb[2] / 2, qb[0] + qb[2] / 2
row_t = 19.5
dfe_x, dfe_w = 1.0, 23.0
dfe_cx = dfe_x + dfe_w / 2
line((px, zone_bottom), (px, bus_t))
line((qx, zone_bottom), (qx, bus_t))
line((px, bus_t), (qx, bus_t))
arrow((50.0, bus_t), (50.0, row_t))

# ----------------------------------------------------------------------------
# 2. Processing row (four boxes)
# ----------------------------------------------------------------------------
row_h = 39.2
row_b = row_t + row_h
gap = 3.0
boxes = [
    ("Deep Feature\nExtraction", dfe_x, dfe_w),
    ("Dimensionality\nReduction", dfe_x + dfe_w + gap, 21.5),
    ("Feature Space\nRepresentation", dfe_x + dfe_w + gap + 21.5 + gap, 21.5),
    ("Kernel\nComparison", dfe_x + dfe_w + gap + 21.5 + gap + 21.5 + gap, 23.0),
]
bodies = []
for title, x, w in boxes:
    bodies.append(header_box(x, row_t, w, row_h, hh, title, fs=7.6))

# horizontal arrows between boxes
mid_t = row_t + row_h / 2
for i in range(3):
    x_end = boxes[i][1] + boxes[i][2]
    x_start = boxes[i + 1][1]
    arrow((x_end, mid_t), (x_start, mid_t))

# ---- 2a. Deep Feature Extraction ------------------------------------------
x0, t0, w0, h0 = bodies[0]
text(x0 + w0 / 2, t0 + 2.3, "ResNet-50 deep features\n(2048-D)", fs=FS,
     box=(x0, t0, w0, 5))


def resnet_block(dom, t_top):
    """mini diagram: domain box -> ResNet-50 trapezoid -> feature column."""
    bh_ = 12.0
    # domain sample box
    dx, dw = x0 + 0.8, 5.6
    rect(dx, t_top, dw, bh_, fc=BODY, lw=0.6)
    text(dx + dw / 2, t_top + 1.3, f"Domain {dom}", fs=5.2, box=(dx, t_top, dw, bh_))
    p = dom.lower()
    samples = [rf"$x_1^{{{p}}}$", rf"$x_2^{{{p}}}$", r"$\vdots$", rf"$x_{{n_{p}}}^{{{p}}}$"]
    ys = [t_top + 3.6, t_top + 6.0, t_top + 8.2, t_top + 10.6]
    for s, ty in zip(samples, ys):
        text(dx + dw / 2, ty, s, fs=6.0, box=(dx, t_top, dw, bh_))
    # trapezoid
    tx0, tx1 = x0 + 8.6, x0 + 14.6
    tri = Polygon([(tx0, T(t_top + 0.6)), (tx1, T(t_top + 3.4)),
                   (tx1, T(t_top + bh_ - 3.4)), (tx0, T(t_top + bh_ - 0.6))],
                  closed=True, fc=BODY2, ec=EDGE, lw=0.6, zorder=2)
    ax.add_patch(tri)
    text((tx0 + tx1) / 2, t_top + bh_ / 2, "ResNet-50", fs=5.0,
         box=(tx0, t_top, tx1 - tx0, bh_))
    # arrows domain -> trapezoid
    for ty in [t_top + 3.6, t_top + 6.0, t_top + 10.6]:
        arrow((dx + dw, ty), (tx0, ty), ms=4, lw=0.5)
    # feature column
    fx, fw = x0 + 16.6, 5.0
    cell = 2.8
    fy0 = t_top + (bh_ - 4 * cell) / 2
    feats = [rf"$f_1^{{{p}}}$", rf"$f_2^{{{p}}}$", r"$\vdots$", rf"$f_{{n_{p}}}^{{{p}}}$"]
    for k, s in enumerate(feats):
        ct = fy0 + k * cell
        rect(fx, ct, fw, cell, fc=BODY, lw=0.6)
        text(fx + fw / 2, ct + cell / 2, s, fs=6.0, box=(fx, ct, fw, cell))
    # arrow trapezoid -> column
    arrow((tx1, t_top + bh_ / 2), (fx, t_top + bh_ / 2), ms=5, lw=0.6)


resnet_block("P", t0 + 6.0)
resnet_block("Q", t0 + 20.0)

# ---- 2b. Dimensionality Reduction -----------------------------------------
x1, t1, w1, h1 = bodies[1]
text(x1 + w1 / 2, t1 + 1.6, "PCA to 32 components", fs=FS, box=(x1, t1, w1, 3))
# matrix (2048-D features, all samples)
mx, mw = x1 + 2.0, 7.0
mt, mh = t1 + 9.6, 19.0
ncol, cell_h = 5, 1.5
n_top, n_bot = 5, 5
cw = mw / ncol
text(mx + mw / 2, t1 + 6.0, "2048-D features\n(from ResNet-50)", fs=6.2,
     box=(mx - 2.0, t1 + 3.2, mw + 4.0, 5.5))
for r in range(n_top):
    for c in range(ncol):
        rect(mx + c * cw, mt + r * cell_h, cw, cell_h, fc=BODY, lw=0.45)
for r in range(n_bot):
    for c in range(ncol):
        rect(mx + c * cw, mt + mh - (n_bot - r) * cell_h, cw, cell_h, fc=BODY, lw=0.45)
# outer border of the matrix + dots in the middle
rect(mx, mt, mw, mh, fc="none", lw=0.6)
text(mx + mw / 2, mt + mh / 2, r"$\vdots$", fs=7)
text(mx + mw / 2, mt + mh + 2.5, "All samples\n($P \\cup Q$)", fs=6.5,
     box=(mx - 1.5, mt + mh + 0.3, mw + 3, 5))
# PCA column (32-D)
cx_, cw_ = x1 + 16.0, 2.4
text(cx_ + cw_ / 2, t1 + 6.0, "32-D features\n(PCA)", fs=6.0,
     box=(cx_ - 3.0, t1 + 3.2, cw_ + 6.0, 5.5))
for r in range(n_top):
    rect(cx_, mt + r * cell_h, cw_, cell_h, fc=BODY, lw=0.45)
for r in range(n_bot):
    rect(cx_, mt + mh - (n_bot - r) * cell_h, cw_, cell_h, fc=BODY, lw=0.45)
rect(cx_, mt, cw_, mh, fc="none", lw=0.6)
text(cx_ + cw_ / 2, mt + mh / 2, r"$\vdots$", fs=7)
text(cx_ + cw_ / 2, mt + mh + 2.5, "PCA space\n(32-D)", fs=6.5,
     box=(cx_ - 3, mt + mh + 0.3, cw_ + 6, 5))
# arrow matrix -> column
arrow((mx + mw + 1.0, mt + mh / 2), (cx_ - 1.0, mt + mh / 2), ms=7, lw=0.7)

# ---- 2c. Feature Space Representation -------------------------------------
x2, t2, w2, h2 = bodies[2]
ox, ot = x2 + 11.0, t2 + 18.0        # origin of the PC1/PC2 axes
ax_left, ax_right = x2 + 2.0, x2 + 19.0
ax_top, ax_bot = t2 + 3.0, t2 + 29.5
arrow((ax_left, ot), (ax_right, ot), ms=6, lw=0.6)      # PC1
arrow((ox, ax_bot), (ox, ax_top), ms=6, lw=0.6)         # PC2
text(ax_right - 0.2, ot + 1.6, "PC1", fs=5.8, ha="right", va="center")
text(ox + 0.8, ax_top + 0.2, "PC2", fs=5.8, ha="left", va="center")
rng = np.random.default_rng(11)


def blob(cx, cy, rx, ry, n, tilt=0.0):
    """rounded elliptical cloud of n points (uniform in an ellipse), like the
    original hand-drawn clusters."""
    r = np.sqrt(rng.uniform(0.15, 1.0, n))
    th = rng.uniform(0, 2 * np.pi, n)
    xs, ys = r * np.cos(th) * rx, r * np.sin(th) * ry
    ct, st = np.cos(tilt), np.sin(tilt)
    return np.column_stack([cx + ct * xs - st * ys, cy + st * xs + ct * ys])


# P cloud (dark) upper-left, Q cloud (grey) lower-right
pc = blob(x2 + 6.3, t2 + 10.0, 4.0, 4.6, 30, tilt=-0.35)
pc[:, 0] = np.clip(pc[:, 0], x2 + 2.4, ox - 1.2)
pc[:, 1] = np.clip(pc[:, 1], ax_top + 2.0, ot - 1.8)
qc = blob(x2 + 15.2, t2 + 25.0, 3.6, 4.0, 30, tilt=0.3)
qc[:, 0] = np.clip(qc[:, 0], ox + 1.2, ax_right - 0.8)
qc[:, 1] = np.clip(qc[:, 1], ot + 1.8, ax_bot - 0.8)
ax.scatter(pc[:, 0], T(pc[:, 1]), s=5.5, c="#3D3D3D", lw=0, zorder=6)
ax.scatter(qc[:, 0], T(qc[:, 1]), s=5.5, c="#9A9A9A", lw=0, zorder=6)
text(x2 + 3.0, t2 + 4.2, "P", fs=8.5, weight="bold", color="#3D3D3D")
text(x2 + 19.8, t2 + 28.9, "Q", fs=8.5, weight="bold", color="#6F6F6F")
text(x2 + w2 / 2, t2 + 31.8, "Feature distribution in PCA space", fs=6.3,
     box=(x2, t2 + 30.0, w2, 3.8))

# ---- 2d. Kernel Comparison ------------------------------------------------
x3, t3, w3, h3 = bodies[3]
text(x3 + w3 / 2, t3 + 2.5, "RBF kernel\nMedian-heuristic bandwidth", fs=FS,
     box=(x3, t3, w3, 5.5))
ix, iw = x3 + 1.2, w3 - 2.4
it, ihh = t3 + 6.8, 3.0
rows = ["Intra-domain P similarity\n(P vs P)",
        "Intra-domain Q similarity\n(Q vs Q)",
        "Cross-domain similarity\n(P vs Q)"]
rh = 6.9
ih = ihh + rh * len(rows)
rect(ix, it, iw, ih, fc=BODY, lw=0.7)
rect(ix, it, iw, ihh, fc=BODY2, lw=0.7)
text(ix + iw / 2, it + ihh / 2, "Kernel-based Comparison", fs=6.8, weight="bold",
     box=(ix, it, iw, ihh))
for k, s in enumerate(rows):
    rt = it + ihh + k * rh
    if k > 0:
        line((ix, rt), (ix + iw, rt), lw=0.5)
    text(ix + iw / 2, rt + rh / 2, wrap(s, iw - 1.0, fs=6.8), fs=6.8,
         box=(ix, rt, iw, rh))

# ----------------------------------------------------------------------------
# 3. MMD Estimation
# ----------------------------------------------------------------------------
mmd_x, mmd_t, mmd_w, mmd_h = 30.0, 61.7, 40.0, 7.6
mb = header_box(mmd_x, mmd_t, mmd_w, mmd_h, hh, "MMD Estimation")
text(mmd_x + mmd_w / 2, mb[1] + mb[3] / 2,
     "Non-parametric distribution difference between domains", fs=FS,
     box=(mmd_x, mb[1], mmd_w, mb[3]))
entry_t = mb[1] + mb[3] / 2
kc_cx = boxes[3][1] + boxes[3][2] / 2
elbow((dfe_cx, row_b), (mmd_x, entry_t), angleA=90, angleB=0)
elbow((kc_cx, row_b), (mmd_x + mmd_w, entry_t), angleA=90, angleB=0)

# ----------------------------------------------------------------------------
# 4. Output (accent)
# ----------------------------------------------------------------------------
out_t, out_h = 72.5, 9.0
arrow((50, mmd_t + mmd_h), (50, out_t))
ob = header_box(1, out_t, 98, out_h, hh, "Output", head_fc=ACCENT, body_fc=BODY)
rect(1, out_t, 98, out_h, fc="none", ec=ACCENT, lw=1.0, z=3)
text(50, ob[1] + ob[3] / 2, "MMD score\nKernel-based global shift indicator",
     fs=FS, box=(1, ob[1], 98, ob[3]))

# ----------------------------------------------------------------------------
# overflow check
# ----------------------------------------------------------------------------
fig.canvas.draw()
rend = fig.canvas.get_renderer()
problems = 0
for a, (bx_, bt_, bw_, bh_) in TEXTS:
    bb = a.get_window_extent(rend)
    x0d, y0d = ax.transData.transform((bx_, T(bt_ + bh_)))
    x1d, y1d = ax.transData.transform((bx_ + bw_, T(bt_)))
    tol = 0.5
    if bb.x0 < x0d - tol or bb.x1 > x1d + tol or bb.y0 < y0d - tol or bb.y1 > y1d + tol:
        problems += 1
        print(f"OVERFLOW: {a.get_text()!r}: text=({bb.x0:.1f},{bb.y0:.1f})-({bb.x1:.1f},{bb.y1:.1f}) "
              f"box=({x0d:.1f},{y0d:.1f})-({x1d:.1f},{y1d:.1f})")
print(f"overflow problems: {problems}")

png = os.path.join(OUT_DIR, "fig_3_5_MMD_scheme.png")
pdf = os.path.join(OUT_DIR, "fig_3_5_MMD_scheme.pdf")
fig.savefig(png, dpi=400, facecolor="white")
fig.savefig(pdf, facecolor="white")
print("saved", png)
print("saved", pdf)
