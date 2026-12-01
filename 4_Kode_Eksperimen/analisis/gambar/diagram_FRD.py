"""Figure 3.3 - Frechet Radiomic Distance (FRD) implementation scheme.

English vector redraw of the original Indonesian raster
(figures_BACKUP_20260902/fig_3_4_KL_divergence.png, "Gambar 3.5").
"""
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle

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

W, H = 100.0, 82.0
FIG_W = 6.3
fig = plt.figure(figsize=(FIG_W, FIG_W * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.set_axis_off()

_checks = []  # (text artist, (x0, y0, x1, y1)) for overflow verification


def box(x0, y0, x1, y1, fill="white", edge=EDGE, lw=0.8, style="round", ls="-", z=1):
    bs = "round,pad=0.02,rounding_size=0.9" if style == "round" else "square,pad=0"
    p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=bs,
                       fc=fill, ec=edge, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def text(x, y, s, size=8, bold=False, color="#111111", ha="center", va="center",
         wrap=None, bounds=None, z=5, lsp=1.15):
    if wrap:
        s = "\n".join(textwrap.wrap(s, wrap))
    t = ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal",
                color=color, ha=ha, va=va, zorder=z, linespacing=lsp)
    if bounds is not None:
        _checks.append((t, bounds, s))
    return t


def arrow(p0, p1, lw=0.8, z=3):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9,
                        color=EDGE, lw=lw, shrinkA=0, shrinkB=0, zorder=z)
    ax.add_patch(a)


def cxr(cx, cy, w, h):
    """Schematic chest-radiograph placeholder (vector)."""
    frame = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                           boxstyle="round,pad=0,rounding_size=0.4",
                           fc="#2A2A2A", ec="#3D3D3D", lw=0.5, zorder=2)
    ax.add_patch(frame)
    parts = [
        # soft tissue / thorax
        Ellipse((cx, cy - 0.1 * h), 0.92 * w, 0.95 * h, fc="#6E6E6E", ec="none", zorder=2.1),
        # lung fields
        Ellipse((cx - 0.22 * w, cy + 0.02 * h), 0.36 * w, 0.62 * h, fc="#B9B9B9", ec="none", zorder=2.2),
        Ellipse((cx + 0.22 * w, cy + 0.02 * h), 0.36 * w, 0.62 * h, fc="#B9B9B9", ec="none", zorder=2.2),
        # spine / mediastinum
        Rectangle((cx - 0.05 * w, cy - 0.42 * h), 0.10 * w, 0.84 * h, fc="#8C8C8C", ec="none", zorder=2.25),
        # heart shadow
        Ellipse((cx + 0.05 * w, cy - 0.16 * h), 0.30 * w, 0.30 * h, fc="#7A7A7A", ec="none", zorder=2.3),
        # diaphragm
        Ellipse((cx, cy - 0.52 * h), 0.95 * w, 0.30 * h, fc="#5A5A5A", ec="none", zorder=2.35),
    ]
    for p in parts:
        ax.add_patch(p)
        p.set_clip_path(frame)


# ---------------------------------------------------------------- geometry
LX0, LX1 = 0.8, 11.6           # left zone-label column
MX0, MX1 = 13.2, 99.2          # main diagram column

# zone vertical extents (top -> bottom)
Z1 = (55.0, 81.2)
Z2 = (34.5, 53.5)
Z3 = (14.0, 33.0)
Z4 = (0.8, 12.5)

# ---------------------------------------------------------------- zone labels
zone_labels = [
    (Z1, "Zone 1", "Domain comparison"),
    (Z2, "Zone 2", "Radiomic feature extraction (21-D)"),
    (Z3, "Zone 3", "Feature distribution estimation"),
    (Z4, "Zone 4", "Output"),
]
for (y0, y1), title, sub in zone_labels:
    cy = (y0 + y1) / 2
    lines = textwrap.wrap(sub, 12)
    hbox = 3.2 + 2.1 * len(lines) + 1.6
    by0, by1 = cy - hbox / 2, cy + hbox / 2
    box(LX0, by0, LX1, by1, fill=ZONE, ls="--", lw=0.7)
    text((LX0 + LX1) / 2, by1 - 2.0, title, size=7.5, bold=True,
         bounds=(LX0, by0, LX1, by1))
    text((LX0 + LX1) / 2, by1 - 3.6, "\n".join(lines), size=7, va="top",
         bounds=(LX0, by0, LX1, by1))

# dashed zone separators (left column + small overhang, as in the original)
for ysep in (Z1[0] - 0.75, Z2[0] - 0.75, Z3[0] - 0.75):
    ax.plot([0.3, 27], [ysep, ysep], ls=(0, (3, 2)), lw=0.6, color="#7A7A7A", zorder=0.5)

# ---------------------------------------------------------------- Zone 1
# outer comparison container
box(MX0, Z1[0] + 0.8, MX1, Z1[1] - 0.6, fill="white", style="round")
box(MX0, Z1[1] - 4.2, MX1, Z1[1] - 0.6, fill=HEAD, edge=HEAD, style="round")
text((MX0 + MX1) / 2, Z1[1] - 2.4, "Two-domain comparison", size=8, bold=True,
     color="white", bounds=(MX0, Z1[1] - 4.2, MX1, Z1[1] - 0.6))

dom_y0, dom_y1 = Z1[0] + 2.2, Z1[1] - 5.6
dom_boxes = [
    (MX0 + 1.4, MX0 + 42.6, "Domain A", "(e.g. D1)"),
    (MX1 - 42.6, MX1 - 1.4, "Domain B", "(e.g. D4)"),
]
dom_centers = []
for x0, x1, name, ex in dom_boxes:
    box(x0, dom_y0, x1, dom_y1, fill="white")
    cx = (x0 + x1) / 2
    dom_centers.append(cx)
    t = text(cx, dom_y1 - 1.9, r"$\bf{" + name.replace(" ", r"\ ") + "}$ " + ex,
             size=8, bounds=(x0, dom_y0, x1, dom_y1))
    img_w, img_h = 11.4, 11.4
    img_cy = dom_y0 + 3.3 + img_h / 2
    for k, icx in enumerate((cx - 13.2, cx, cx + 13.2)):
        cxr(icx, img_cy, img_w, img_h)
        text(icx, dom_y0 + 1.5, "CXR sample", size=7, bounds=(x0, dom_y0, x1, dom_y1))

# ---------------------------------------------------------------- Zone 2
ext_y0, ext_y1 = Z2[0] + 1.4, Z2[1] - 1.0
ext_boxes = [(MX0 + 2.0, MX0 + 40.6), (MX1 - 40.6, MX1 - 2.0)]
ext_centers = []
for x0, x1 in ext_boxes:
    box(x0, ext_y0, x1, ext_y1, fill="white")
    cx = (x0 + x1) / 2
    ext_centers.append(cx)
    text(cx, ext_y1 - 1.9, "Radiomic feature extraction (21-D)", size=8, bold=True,
         bounds=(x0, ext_y0, x1, ext_y1))
    # sub-box 1
    s1y0, s1y1 = ext_y1 - 8.0, ext_y1 - 4.0
    box(x0 + 2.0, s1y0, x1 - 2.0, s1y1, fill=BODY, style="square")
    text(cx, (s1y0 + s1y1) / 2, "16-bin intensity histogram", size=7.5,
         bounds=(x0 + 2, s1y0, x1 - 2, s1y1))
    # sub-box 2
    s2y0, s2y1 = ext_y0 + 1.6, ext_y1 - 9.2
    box(x0 + 2.0, s2y0, x1 - 2.0, s2y1, fill=BODY, style="square")
    text(cx, (s2y0 + s2y1) / 2,
         "5 intensity statistics:\nmean, std, median, p25, p75", size=7.5,
         bounds=(x0 + 2, s2y0, x1 - 2, s2y1))

# domain -> extraction arrows
for dcx, ecx in zip(dom_centers, ext_centers):
    arrow((dcx, dom_y0), (dcx, ext_y1))

# ---------------------------------------------------------------- Zone 3
est_y0, est_y1 = Z3[0] + 2.0, Z3[1] - 1.0
est_boxes = [(MX0 + 0.6, MX0 + 28.6, "A"), (MX1 - 28.6, MX1 - 0.6, "B")]
est_edges = []
for x0, x1, d in est_boxes:
    box(x0, est_y0, x1, est_y1, fill="white")
    cx = (x0 + x1) / 2
    text(cx, est_y1 - 1.9, "Feature distribution estimation", size=7.8, bold=True,
         bounds=(x0, est_y0, x1, est_y1))
    sy0, sy1 = est_y0 + 1.8, est_y1 - 4.0
    mid = (x0 + x1) / 2
    box(x0 + 2.0, sy0, mid - 1.0, sy1, fill=BODY, style="square")
    box(mid + 1.0, sy0, x1 - 2.0, sy1, fill=BODY, style="square")
    text((x0 + 2.0 + mid - 1.0) / 2, (sy0 + sy1) / 2, r"$\mu_{%s}$" % d, size=10,
         bounds=(x0 + 2, sy0, mid - 1, sy1))
    text((mid + 1.0 + x1 - 2.0) / 2, (sy0 + sy1) / 2, r"$\Sigma_{%s}$" % d, size=10,
         bounds=(mid + 1, sy0, x1 - 2, sy1))
    est_edges.append((x0, x1, cx))

# extraction -> estimation arrows (vertical, at estimation-box centre)
for (x0, x1, cx) in est_edges:
    arrow((cx, ext_y0), (cx, est_y1))

# FRD comparison box (centre)
frd_x0, frd_x1 = est_edges[0][1] + 3.6, est_edges[1][0] - 3.6
frd_y0, frd_y1 = est_y0, est_y1
frd_cx = (frd_x0 + frd_x1) / 2
box(frd_x0, frd_y0, frd_x1, frd_y1, fill=BODY)
text(frd_cx, frd_y1 - 2.6, "FRD comparison", size=8.5, bold=True,
     bounds=(frd_x0, frd_y0, frd_x1, frd_y1))
text(frd_cx, (frd_y0 + frd_y1) / 2 - 1.6,
     "Distance between the means and covariances of the two domains",
     size=7.5, wrap=26, bounds=(frd_x0, frd_y0, frd_x1, frd_y1))

# estimation -> FRD arrows (horizontal)
ymid = (est_y0 + est_y1) / 2 - 1.0
arrow((est_edges[0][1], ymid), (frd_x0, ymid))
arrow((est_edges[1][0], ymid), (frd_x1, ymid))

# ---------------------------------------------------------------- Zone 4
out_x0, out_x1 = MX0 + 2.0, MX1 - 2.0
out_y0, out_y1 = Z4[0] + 1.0, Z4[1] - 0.6
box(out_x0, out_y0, out_x1, out_y1, fill=ACCENT_TINT, edge=ACCENT, lw=1.1)
box(out_x0, out_y1 - 3.4, out_x1, out_y1, fill=ACCENT, edge=ACCENT, lw=1.1)
text((out_x0 + out_x1) / 2, out_y1 - 1.7, "Output", size=8.5, bold=True, color="white",
     bounds=(out_x0, out_y1 - 3.4, out_x1, out_y1))
text((out_x0 + out_x1) / 2, (out_y0 + out_y1 - 3.4) / 2,
     "Radiomic distribution distance score\nModel-agnostic global shift indicator",
     size=7.8, color="#111111", bounds=(out_x0, out_y0, out_x1, out_y1 - 3.4), lsp=1.35)

# FRD -> output arrow
arrow((frd_cx, frd_y0), (frd_cx, out_y1))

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

OUT = r"D:\UPJ\SEM 7\Dokumen TA\i Repo Karya Akhir Fikri\1_Naskah_Publikasi\figur-naskah\fig_3_3_FRD_scheme"
fig.savefig(OUT + ".png", dpi=400, facecolor="white")
fig.savefig(OUT + ".pdf", facecolor="white")
print("saved", OUT + ".png / .pdf")
