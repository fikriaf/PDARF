"""Figure 3.3 - FRD implementation scheme, LANDSCAPE layout.

Same content and visual style as diagram_FRD.py; only the layout is transposed:
the four zones now flow left-to-right as columns, and the two domains (A, B)
are stacked as two rows instead of sitting side by side.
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
ACCENT = "#2A2A2A"
ACCENT_TINT = "#E2E2E2"

W, H = 152.0, 76.0
FIG_W = 7.1
fig = plt.figure(figsize=(FIG_W, FIG_W * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H)
ax.set_aspect("equal"); ax.set_axis_off()

_checks = []


def box(x0, y0, x1, y1, fill="white", edge=EDGE, lw=0.8, style="round", ls="-", z=1):
    bs = "round,pad=0.02,rounding_size=0.9" if style == "round" else "square,pad=0"
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=bs,
                                fc=fill, ec=edge, lw=lw, ls=ls, zorder=z))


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
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9,
                                 color=EDGE, lw=lw, shrinkA=0, shrinkB=0, zorder=z))


def cxr(cx, cy, w, h):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.4",
                                fc="#2A2A2A", ec="#3D3D3D", lw=0.5, zorder=2))
    for p in [
        Ellipse((cx, cy - 0.10 * h), 0.92 * w, 0.95 * h, fc="#6E6E6E", ec="none", zorder=2.1),
        Ellipse((cx - 0.22 * w, cy + 0.02 * h), 0.36 * w, 0.62 * h, fc="#B9B9B9", ec="none", zorder=2.2),
        Ellipse((cx + 0.22 * w, cy + 0.02 * h), 0.36 * w, 0.62 * h, fc="#B9B9B9", ec="none", zorder=2.2),
        Rectangle((cx - 0.05 * w, cy - 0.42 * h), 0.10 * w, 0.84 * h, fc="#8C8C8C", ec="none", zorder=2.25),
        Ellipse((cx + 0.05 * w, cy - 0.16 * h), 0.30 * w, 0.30 * h, fc="#7A7A7A", ec="none", zorder=2.3),
        Ellipse((cx, cy - 0.46 * h), 0.80 * w, 0.26 * h, fc="#9A9A9A", ec="none", zorder=2.35),
    ]:
        ax.add_patch(p)


# ───────────────────────────────────────────── geometry
COLS = [(3.0, 47.0), (51.0, 91.0), (95.0, 117.0), (121.0, 149.0)]   # C1..C4
ROW_A = (41.0, 66.0)
ROW_B = (13.0, 38.0)
HDR_Y = 68.5
OUT_Y = (1.2, 10.2)

# ───────────────────────────────────────────── stage headers (were "Zone" labels)
for (x0, x1), title, sub in [
    (COLS[0], "Zone 1", "Domain comparison"),
    (COLS[1], "Zone 2", "Radiomic feature extraction (21-D)"),
    (COLS[2], "Zone 3", "Feature distribution estimation"),
    (COLS[3], "Zone 4", "FRD comparison"),
]:
    cx = (x0 + x1) / 2
    box(x0, HDR_Y - 0.4, x1, HDR_Y + 6.4, fill=ZONE, ls="--", lw=0.7)
    text(cx, HDR_Y + 4.4, title, size=7.5, bold=True, bounds=(x0, HDR_Y - 0.4, x1, HDR_Y + 6.4))
    text(cx, HDR_Y + 1.7, "\n".join(textwrap.wrap(sub, 30)), size=7,
         bounds=(x0, HDR_Y - 0.4, x1, HDR_Y + 6.4))

# dashed column separators
for xs in (COLS[1][0] - 2.0, COLS[2][0] - 2.0, COLS[3][0] - 2.0):
    ax.plot([xs, xs], [11.5, HDR_Y - 1.5], ls=(0, (3, 2)), lw=0.6, color="#7A7A7A", zorder=0.5)

rows = [(ROW_A, "A", "(e.g. D1)"), (ROW_B, "B", "(e.g. D4)")]

# ───────────────────────────────────────────── Zone 1: domains
x0, x1 = COLS[0]
for (ry0, ry1), tag, ex in rows:
    box(x0, ry0, x1, ry1, fill="white")
    box(x0, ry1 - 4.0, x1, ry1, fill=HEAD, edge=HEAD)
    text((x0 + x1) / 2, ry1 - 2.0, f"Domain {tag}  {ex}", size=8, bold=True, color="white",
         bounds=(x0, ry1 - 4.0, x1, ry1))
    img_w = img_h = 11.0
    img_cy = ry0 + 4.0 + img_h / 2
    ccx = (x0 + x1) / 2
    for icx in (ccx - 13.0, ccx, ccx + 13.0):
        cxr(icx, img_cy, img_w, img_h)
        text(icx, ry0 + 2.0, "CXR sample", size=6.6, bounds=(x0, ry0, x1, ry1))

# ───────────────────────────────────────────── Zone 2: radiomic extraction
x0, x1 = COLS[1]
for (ry0, ry1), tag, _ in rows:
    box(x0, ry0, x1, ry1, fill="white")
    text((x0 + x1) / 2, ry1 - 2.4, "Radiomic feature extraction (21-D)", size=7.8, bold=True,
         bounds=(x0, ry0, x1, ry1))
    s1y0, s1y1 = ry1 - 11.0, ry1 - 5.2
    box(x0 + 2.2, s1y0, x1 - 2.2, s1y1, fill=BODY, style="square")
    text((x0 + x1) / 2, (s1y0 + s1y1) / 2, "16-bin intensity histogram", size=7.3,
         bounds=(x0 + 2.2, s1y0, x1 - 2.2, s1y1))
    s2y0, s2y1 = ry0 + 2.0, ry1 - 12.4
    box(x0 + 2.2, s2y0, x1 - 2.2, s2y1, fill=BODY, style="square")
    text((x0 + x1) / 2, (s2y0 + s2y1) / 2,
         "5 intensity statistics:\nmean, std, median, p25, p75", size=7.3,
         bounds=(x0 + 2.2, s2y0, x1 - 2.2, s2y1))

# ───────────────────────────────────────────── Zone 3: distribution estimation
x0, x1 = COLS[2]
for (ry0, ry1), tag, _ in rows:
    box(x0, ry0, x1, ry1, fill="white")
    text((x0 + x1) / 2, ry1 - 2.4, "Feature distribution\nestimation", size=7.5, bold=True,
         bounds=(x0, ry0, x1, ry1), lsp=1.25)
    sy0, sy1 = ry0 + 2.6, ry1 - 7.6
    mid = (x0 + x1) / 2
    box(x0 + 2.2, sy0, mid - 0.9, sy1, fill=BODY, style="square")
    box(mid + 0.9, sy0, x1 - 2.2, sy1, fill=BODY, style="square")
    text((x0 + 2.2 + mid - 0.9) / 2, (sy0 + sy1) / 2, r"$\mu_{%s}$" % tag, size=10,
         bounds=(x0 + 2.2, sy0, mid - 0.9, sy1))
    text((mid + 0.9 + x1 - 2.2) / 2, (sy0 + sy1) / 2, r"$\Sigma_{%s}$" % tag, size=10,
         bounds=(mid + 0.9, sy0, x1 - 2.2, sy1))

# ───────────────────────────────────────────── Zone 4: FRD comparison (spans the two rows)
fx0, fx1 = COLS[3]
fy0, fy1 = 27.0, 52.0
fcx = (fx0 + fx1) / 2
box(fx0, fy0, fx1, fy1, fill=BODY)
text(fcx, fy1 - 3.0, "FRD comparison", size=8.5, bold=True, bounds=(fx0, fy0, fx1, fy1))
text(fcx, (fy0 + fy1) / 2 - 2.0,
     "Distance between the means and covariances of the two domains",
     size=7.3, wrap=24, bounds=(fx0, fy0, fx1, fy1), lsp=1.3)

# ───────────────────────────────────────────── horizontal flow arrows
for (ry0, ry1), _, _ in rows:
    ymid = (ry0 + ry1) / 2
    arrow((COLS[0][1], ymid), (COLS[1][0], ymid))
    arrow((COLS[1][1], ymid), (COLS[2][0], ymid))
arrow((COLS[2][1], (ROW_A[0] + ROW_A[1]) / 2), (fx0, fy1 - 5.0))
arrow((COLS[2][1], (ROW_B[0] + ROW_B[1]) / 2), (fx0, fy0 + 5.0))

# ───────────────────────────────────────────── Output bar (full width, as in the original)
ox0, ox1 = 3.0, 149.0
oy0, oy1 = OUT_Y
box(ox0, oy0, ox1, oy1, fill=ACCENT_TINT, edge=ACCENT, lw=1.1)
box(ox0, oy1 - 3.4, ox1, oy1, fill=ACCENT, edge=ACCENT, lw=1.1)
text((ox0 + ox1) / 2, oy1 - 1.7, "Output", size=8.5, bold=True, color="white",
     bounds=(ox0, oy1 - 3.4, ox1, oy1))
text((ox0 + ox1) / 2, (oy0 + oy1 - 3.4) / 2,
     "Radiomic distribution distance score          Model-agnostic global shift indicator",
     size=7.8, color="#111111", bounds=(ox0, oy0, ox1, oy1 - 3.4))
arrow((fcx, fy0), (fcx, oy1))

# ───────────────────────────────────────────── overflow check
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
        print("OVERFLOW: %r box=(%.1f,%.1f)-(%.1f,%.1f) text=(%.1f,%.1f)-(%.1f,%.1f)"
              % (s[:38], bx0, by0, bx1, by1, dx0, dy0, dx1, dy1))
print("overflow problems:", problems)

OUT = r"D:\UPJ\SEM 7\Dokumen TA\i Repo Karya Akhir Fikri\1_Naskah_Publikasi\figur-naskah\fig_3_3_FRD_scheme"
fig.savefig(OUT + ".png", dpi=400, facecolor="white")
fig.savefig(OUT + ".pdf", facecolor="white")
print("saved", OUT, "| aspect %.2f" % (W / H))
