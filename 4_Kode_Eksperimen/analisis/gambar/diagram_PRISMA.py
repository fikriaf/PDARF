"""Figure 2.1 - PRISMA 2020 flow diagram for the PDARF systematic literature review.

English vector redraw of the original Indonesian raster
(figures_BACKUP_20260902/fig_2_2_Babar_CT.png, "Gambar 2.1").
"""
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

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

W, H = 100.0, 128.0
FIG_W = 6.3
UNITS_PER_IN = W / FIG_W
fig = plt.figure(figsize=(FIG_W, FIG_W * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.set_axis_off()

renderer = fig.canvas.get_renderer()
inv = ax.transData.inverted()
_checks = []  # (text artist, (x0, y0, x1, y1), label) for overflow verification

BULLET = "\u2022 "
NBSP = "\u00a0"


def box(x0, y0, x1, y1, fill="white", edge=EDGE, lw=0.8, style="round", ls="-", z=1):
    bs = "round,pad=0.02,rounding_size=0.8" if style == "round" else "square,pad=0"
    p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=bs,
                       fc=fill, ec=edge, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def wrap_chars(s, chars):
    """Wrap each explicit line of s to at most `chars` characters.

    "(n = x)" counts are made unbreakable, and bullet items get a hanging
    indent so a wrapped continuation line aligns under the item text rather
    than under the bullet glyph.
    """
    s = s.replace("(n = ", "(n" + NBSP + "=" + NBSP)
    out = []
    for ln in s.split("\n"):
        if ln.startswith(BULLET):
            wrapped = textwrap.wrap(ln, chars, subsequent_indent="   ")
        else:
            wrapped = textwrap.wrap(ln, chars)
        out.extend(wrapped or [""])
    return "\n".join(out)


def est_chars(inner_units, size, bold=False):
    """Initial characters-per-line estimate for an inner width in data units."""
    em_frac = 0.48 if bold else 0.44
    char_in = size * em_frac / 72.0
    return max(6, int(inner_units / UNITS_PER_IN / char_in))


def text_width(t):
    bb = t.get_window_extent(renderer)
    (dx0, _), (dx1, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    return dx1 - dx0


def text(x, y, s, size=8, bold=False, italic=False, color=INK, ha="center",
         va="center", bounds=None, z=5, lsp=1.2, rotation=0):
    t = ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal",
                fontstyle="italic" if italic else "normal", color=color,
                ha=ha, va=va, zorder=z, linespacing=lsp, rotation=rotation,
                rotation_mode="anchor" if rotation else "default")
    if bounds is not None:
        _checks.append((t, bounds, s))
    return t


def text_height(t):
    bb = t.get_window_extent(renderer)
    (_, dy0), (_, dy1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    return dy1 - dy0


def stack(x0, x1, ytop, entries, bounds, pad_x=1.0, color=INK, ha="center"):
    """Place a vertical stack of text entries inside [x0, x1] starting at ytop.

    entries: list of (string, size, bold, gap_after, indent_units)
    Returns the y of the bottom of the last entry.
    """
    inner = (x1 - x0) - 2 * pad_x
    y = ytop
    for s, size, bold, gap, indent in entries:
        avail = inner - indent
        if ha == "center":
            xt = (x0 + x1) / 2 + indent / 2
        else:
            xt = x0 + pad_x + indent
        chars = est_chars(avail, size, bold)
        # measure the real rendered width and tighten the wrap until it fits
        while True:
            t = text(xt, y, wrap_chars(s, chars), size=size, bold=bold, color=color,
                     ha=ha, va="top", bounds=bounds)
            if text_width(t) <= avail or chars <= 6:
                break
            t.remove()
            _checks.pop()
            chars -= 1
        y -= text_height(t) + gap
    return y


def arrow(p0, p1, lw=0.8, z=3):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9,
                        color=EDGE, lw=lw, shrinkA=0, shrinkB=0, zorder=z)
    ax.add_patch(a)


def line(pts, lw=0.8, z=3):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=EDGE, lw=lw, solid_capstyle="round",
            solid_joinstyle="round", zorder=z)


# ---------------------------------------------------------------- geometry
SX0, SX1 = 0.8, 5.4            # zone-label strip
LX0, LX1 = 7.0, 32.0           # main left column (databases flow)
EX0, EX1 = 34.0, 60.0          # exclusion column (widened so bullets stay on one line)
RX0, RX1 = 62.0, 85.0          # other-methods column
QX0, QX1 = 87.0, 99.5          # other-methods exclusion column

LCX = (LX0 + LX1) / 2
RCX = (RX0 + RX1) / 2

# ---------------------------------------------------------------- headers
HY0, HY1 = 123.0, 127.0
for x0, x1, s in ((LX0, EX1, "Identification of studies via databases and registers"),
                  (RX0, QX1, "Identification of studies via other methods")):
    box(x0, HY0, x1, HY1, fill=HEAD, edge=HEAD)
    text((x0 + x1) / 2, (HY0 + HY1) / 2, s, size=7.8, bold=True, color="white",
         bounds=(x0, HY0, x1, HY1))

# ---------------------------------------------------------------- zone strips
ZONES = [
    ((97.0, 121.5), "Identification"),
    ((40.5, 95.0), "Screening"),
    ((4.0, 38.0), "Included"),
]
for (y0, y1), lab in ZONES:
    box(SX0, y0, SX1, y1, fill=ZONE, ls="--", lw=0.7)
    text((SX0 + SX1) / 2, (y0 + y1) / 2, lab, size=8, bold=True, rotation=90,
         bounds=(SX0, y0, SX1, y1))

# ---------------------------------------------------------------- Identification
IY0, IY1 = 98.5, 120.5

# Records identified (databases) -- the asterisk is the PRISMA footnote marker
# carried over from the original figure.
box(LX0, IY0, LX1, IY1)
stack(LX0, LX1, IY1 - 1.3, [
    ("Records identified from*:", 8, True, 1.0, 0),
    ("Scopus (n = 28)", 7.5, False, 0.6, 1.0),
    ("PubMed / MEDLINE (n = 23)", 7.5, False, 0.6, 1.0),
    ("IEEE Xplore (n = 19)", 7.5, False, 0.6, 1.0),
    ("Web of Science (n = 17)", 7.5, False, 1.2, 1.0),
    ("Total records identified\n(n = 87)", 8, True, 0, 1.0),
], bounds=(LX0, IY0, LX1, IY1), ha="left", pad_x=1.2)

# Records removed before screening
box(EX0, IY0, EX1, IY1)
stack(EX0, EX1, IY1 - 1.3, [
    ("Records removed before screening:", 8, True, 0.9, 0),
    ("Duplicate records removed (n = 9)", 7.5, False, 0.6, 1.0),
    ("Records marked as ineligible by automation tools (n = 0)", 7.5, False, 0.6, 1.0),
    ("Records removed for other reasons (n = 0)", 7.5, False, 1.0, 1.0),
    ("Total removed (n = 9)", 8, True, 0, 1.0),
], bounds=(EX0, IY0, EX1, IY1), ha="left", pad_x=1.2)

# Records identified (other methods)
box(RX0, IY0, RX1, IY1)
stack(RX0, RX1, IY1 - 1.3, [
    ("Records identified from:", 8, True, 1.0, 0),
    ("Websites (n = 0)", 7.5, False, 0.6, 1.0),
    ("Organisations (n = 0)", 7.5, False, 0.6, 1.0),
    ("Citation searching (n = 3)", 7.5, False, 0.6, 1.0),
    ("etc.", 7.5, False, 1.2, 1.0),
    ("Total (n = 3)", 8, True, 0, 1.0),
], bounds=(RX0, IY0, RX1, IY1), ha="left", pad_x=0.8)

# ---------------------------------------------------------------- Screening (databases)
# Records after duplicate removal
DY0, DY1 = 86.5, 92.5
box(LX0, DY0, LX1, DY1)
text(LCX, (DY0 + DY1) / 2, "Records after\nduplicate removal\n(n = 78)", size=8,
     bold=True, bounds=(LX0, DY0, LX1, DY1))

# Records screened
SY0, SY1 = 71.0, 80.0
box(LX0, SY0, LX1, SY1)
text(LCX, (SY0 + SY1) / 2, "Records screened\n(title & abstract)\n(n = 78)", size=8,
     bold=True, bounds=(LX0, SY0, LX1, SY1))

# Records excluded (title/abstract)
XY0, XY1 = 66.0, 83.0
box(EX0, XY0, EX1, XY1)
stack(EX0, EX1, XY1 - 1.3, [
    ("Records excluded\n(n = 33)", 8, True, 0.9, 0),
    (BULLET + "Irrelevant topic (n = 14)", 7.5, False, 0.45, 0),
    (BULLET + "Non-deep-learning (n = 9)", 7.5, False, 0.45, 0),
    (BULLET + "Paediatric population (n = 6)", 7.5, False, 0.45, 0),
    (BULLET + "Preprint / unverified (n = 4)", 7.5, False, 0, 0),
], bounds=(EX0, XY0, EX1, XY1), ha="left", pad_x=1.3)

# Full-text articles assessed
FY0, FY1 = 47.0, 56.5
box(LX0, FY0, LX1, FY1)
text(LCX, (FY0 + FY1) / 2, "Full-text articles assessed\nfor eligibility\n(n = 45)",
     size=8, bold=True, bounds=(LX0, FY0, LX1, FY1))

# Full-text articles excluded
GY0, GY1 = 43.0, 61.0
box(EX0, GY0, EX1, GY1)
stack(EX0, EX1, GY1 - 1.3, [
    ("Full-text articles\nexcluded with reasons\n(n = 20)", 8, True, 0.9, 0),
    (BULLET + "Non-CXR modality (n = 5)", 7.5, False, 0.45, 0),
    (BULLET + "Non-DL method (n = 4)", 7.5, False, 0.45, 0),
    (BULLET + "Data unavailable (n = 3)", 7.5, False, 0.45, 0),
    (BULLET + "Non-English (n = 3)", 7.5, False, 0.45, 0),
    (BULLET + "Outside PDARF focus (n = 5)", 7.5, False, 0, 0),
], bounds=(EX0, GY0, EX1, GY1), ha="left", pad_x=1.3)

# ---------------------------------------------------------------- Screening (other methods)
PY0, PY1 = 71.0, 78.5
box(RX0, PY0, RX1, PY1)
text(RCX, (PY0 + PY1) / 2, "Reports sought\nfor retrieval\n(n = 3)", size=8, bold=True,
     bounds=(RX0, PY0, RX1, PY1))
box(QX0, PY0, QX1, PY1)
text((QX0 + QX1) / 2, (PY0 + PY1) / 2, "Reports not\nretrieved\n(n = 0)", size=8,
     bold=True, bounds=(QX0, PY0, QX1, PY1))

AY0, AY1 = 51.0, 61.0
box(RX0, AY0, RX1, AY1)
text(RCX, (AY0 + AY1) / 2, "Reports assessed\nfor eligibility\n(n = 3)", size=8, bold=True,
     bounds=(RX0, AY0, RX1, AY1))
box(QX0, AY0, QX1, AY1)
text((QX0 + QX1) / 2, (AY0 + AY1) / 2, "Reports\nexcluded\nwith reasons\n(n = 0)", size=8,
     bold=True, bounds=(QX0, AY0, QX1, AY1))

# ---------------------------------------------------------------- Included
NY0, NY1 = 30.0, 36.5
box(LX0, NY0, EX1, NY1, fill=ACCENT_TINT, edge=ACCENT, lw=1.1)
NCX = (LX0 + EX1) / 2
text(NCX, (NY0 + NY1) / 2, "Studies included in qualitative synthesis\n(n = 28)",
     size=8.5, bold=True, color=ACCENT, bounds=(LX0, NY0, EX1, NY1))

CY0, CY1 = 6.0, 25.0
cats = [
    (LX0, 25.5, "PRIMARY\n(n = 12)",
     "Distribution Shift / Domain Adaptation, Post-COVID Sequelae, Proxy Severity Basis, "
     "DL Architecture, Calibration, XAI"),
    (27.0, 41.0, "SECONDARY\n(n = 3)",
     "Review, meta-analysis, technical report, supporting evidence"),
    (42.5, EX1, "FOUNDATIONAL\n(n = 13)",
     "Grad-CAM, LIME, SHAP, Focal Loss, MMD, DeLong test, ECE, Sampling/Ablation, etc."),
]
cat_cx = []
for x0, x1, head, body in cats:
    box(x0, CY0, x1, CY1, fill=HEAD, edge=HEAD)
    cat_cx.append((x0 + x1) / 2)
    stack(x0, x1, CY1 - 1.4, [
        (head, 8, True, 1.2, 0),
        (body, 7.5, False, 0, 0),
    ], bounds=(x0, CY0, x1, CY1), color="white", pad_x=0.7)

# ---------------------------------------------------------------- arrows
# databases flow
arrow((LX1, (IY0 + IY1) / 2), (EX0, (IY0 + IY1) / 2))
arrow((LCX, IY0), (LCX, DY1))
arrow((LCX, DY0), (LCX, SY1))
arrow((LX1, (SY0 + SY1) / 2), (EX0, (SY0 + SY1) / 2))
arrow((LCX, SY0), (LCX, FY1))
arrow((LX1, (FY0 + FY1) / 2), (EX0, (FY0 + FY1) / 2))
arrow((LCX, FY0), (LCX, NY1))

# other-methods flow
arrow((RCX, IY0), (RCX, PY1))
arrow((RX1, (PY0 + PY1) / 2), (QX0, (PY0 + PY1) / 2))
arrow((RCX, PY0), (RCX, AY1))
arrow((RX1, (AY0 + AY1) / 2), (QX0, (AY0 + AY1) / 2))
# elbow connector into the included box
ELB_Y = 39.0
ELB_X = 46.0
line([(RCX, AY0), (RCX, ELB_Y), (ELB_X, ELB_Y)])
arrow((ELB_X, ELB_Y), (ELB_X, NY1))

# included -> categories (fan-out from the bottom centre)
for cx in cat_cx:
    arrow((NCX, NY0), (cx, CY1))

# ---------------------------------------------------------------- overflow check
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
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

# report how the bullet items wrapped (each should stay on a single line)
for t, _, s in _checks:
    if s.startswith(BULLET) or s.startswith("Records marked"):
        print("%-45r -> %d line(s)" % (s, t.get_text().count("\n") + 1))

OUT = r"D:\UPJ\SEM 7\Dokumen TA\i Repo Karya Akhir Fikri\1_Naskah_Publikasi\figur-naskah\fig_2_1_PRISMA"
fig.savefig(OUT + ".png", dpi=400, facecolor="white", bbox_inches="tight", pad_inches=0.03)
fig.savefig(OUT + ".pdf", facecolor="white", bbox_inches="tight", pad_inches=0.03)
print("saved", OUT + ".png / .pdf")
