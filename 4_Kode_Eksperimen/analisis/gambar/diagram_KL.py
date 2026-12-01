# -*- coding: utf-8 -*-
"""
Figure 3.4 -- KL-divergence scheme on marginal deep-feature distributions.
English vector redraw of the original Indonesian raster figure
(fig_3_5_MMD_scheme.png in figures_BACKUP_20260902).

Layout (data coords, 0..100 x 0..H, aspect equal):
  1. Input Domain Pair            D_i <-> D_j
  2. Deep Feature Source          ResNet-50 deep features (2048-D)
  3. Domain P | KL Divergence | Domain Q
       feature vectors -> 50-bin marginal histogram -> normalised distribution
       P || Q, asymmetric comparison, directional marginal shift
  4. Output (accent)              marginal-distribution asymmetry score
  5. Footnote (dashed)            implementation note
"""
import os
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ----------------------------------------------------------------- style ---
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

EDGE = "#3D3D3D"
HEAD = "#3D3D3D"
BODY_W = "#FFFFFF"
BODY_G = "#F2F2F2"
ZONE = "#F7F7F7"
ACCENT = "#1B5566"
BAR = "#BDBDBD"
LW = 0.8

W = 100.0
H = 78.0
FIG_W = 6.3
FIG_H = FIG_W * H / W

OUT_DIR = r"D:\UPJ\SEM 7\Dokumen TA\i Repo Karya Akhir Fikri\1_Naskah_Publikasi\figur-naskah"
OUT_PNG = os.path.join(OUT_DIR, "fig_3_4_KL_divergence.png")
OUT_PDF = os.path.join(OUT_DIR, "fig_3_4_KL_divergence.pdf")

fig = plt.figure(figsize=(FIG_W, FIG_H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.set_axis_off()


# --------------------------------------------------------------- helpers ---
def box(x, y, w, h, fc=BODY_W, ec=EDGE, ls="-", lw=LW, style="round", z=1):
    bs = "round,pad=0.02,rounding_size=0.6" if style == "round" else "square,pad=0.02"
    p = FancyBboxPatch((x, y), w, h, boxstyle=bs, fc=fc, ec=ec,
                       lw=lw, ls=ls, zorder=z, mutation_aspect=1)
    ax.add_patch(p)
    return p


def header_box(x, y, w, h, title, body_lines=None, hh=2.9, head_fc=HEAD,
               body_fc=BODY_W, body_size=8.0, body_math_size=None,
               style="round", z=2):
    """Rounded box with a dark header strip carrying a white bold title."""
    box(x, y, w, h, fc=body_fc, style=style, z=z)
    # header strip: square top region clipped to rounded outline
    hp = FancyBboxPatch((x, y + h - hh), w, hh,
                        boxstyle="round,pad=0.02,rounding_size=0.6",
                        fc=head_fc, ec=head_fc, lw=0, zorder=z + 1)
    ax.add_patch(hp)
    # square off the lower corners of the strip
    ax.add_patch(FancyBboxPatch((x, y + h - hh), w, hh * 0.55,
                                boxstyle="square,pad=0", fc=head_fc,
                                ec=head_fc, lw=0, zorder=z + 1))
    ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
            fontsize=8, fontweight="bold", color="white", zorder=z + 2)
    if body_lines:
        n = len(body_lines)
        cy = y + (h - hh) / 2
        step = 2.6
        for i, (txt, kw) in enumerate(body_lines):
            yy = cy + (n - 1) * step / 2 - i * step
            d = dict(ha="center", va="center", fontsize=body_size,
                     color="#1A1A1A", zorder=z + 2)
            d.update(kw)
            ax.text(x + w / 2, yy, txt, **d)


def sub_box(x, y, w, h, label, z=3):
    """White inner panel with a bold label on top."""
    box(x, y, w, h, fc=BODY_W, style="round", z=z)
    ax.text(x + w / 2, y + h - 1.35, label, ha="center", va="center",
            fontsize=7.5, fontweight="bold", color="#1A1A1A", zorder=z + 1)


def feature_dots(x, y, w, h, z=4):
    """Three rows of dots: 7 dots, ellipsis, 7 dots."""
    rows = 3
    yy = np.linspace(y + h * 0.72, y + h * 0.20, rows)
    left = np.linspace(x + w * 0.08, x + w * 0.40, 7)
    right = np.linspace(x + w * 0.60, x + w * 0.92, 7)
    for r in yy:
        ax.scatter(left, np.full(7, r), s=3.2, c="#1A1A1A", lw=0, zorder=z)
        ax.scatter(right, np.full(7, r), s=3.2, c="#1A1A1A", lw=0, zorder=z)
        ax.text(x + w / 2, r, r"$\cdots$", ha="center", va="center",
                fontsize=7, color="#1A1A1A", zorder=z)


def make_marginal(seed):
    """Synthetic multimodal 50-bin marginal histogram (illustrative only)."""
    rng = np.random.default_rng(seed)
    b = np.arange(1, 51)
    y = (0.55 * np.exp(-0.5 * ((b - 9) / 4.0) ** 2)
         + 0.70 * np.exp(-0.5 * ((b - 20) / 4.5) ** 2)
         + 0.42 * np.exp(-0.5 * ((b - 33) / 3.5) ** 2)
         + 0.60 * np.exp(-0.5 * ((b - 42) / 3.0) ** 2)
         + 0.08)
    y = y * rng.uniform(0.75, 1.25, size=b.size)
    return b, y


def hist_inset(x, y, w, h, seed, ylabel, normalised):
    """Small bar chart drawn inside the panel."""
    ia = ax.inset_axes([x, y, w, h], transform=ax.transData)
    b, v = make_marginal(seed)
    if normalised:
        v = v / v.max() * 0.72
    else:
        v = v * 100.0
    ia.bar(b, v, width=0.85, color=BAR, edgecolor=EDGE, linewidth=0.3)
    ia.set_xlim(0.3, 50.7)
    ia.set_xticks([1, 50])
    ia.set_xticklabels(["1", "50"], fontsize=6)
    ia.set_xlabel("Bin index (1–50)", fontsize=6.5, labelpad=1.0)
    if normalised:
        ia.set_ylim(0, 1.0)
        ia.set_yticks([0.0, 0.5, 1.0])
        ia.set_yticklabels(["0.0", "0.5", "1.0"], fontsize=6)
    else:
        ia.set_ylim(0, v.max() * 1.12)
        ia.set_yticks([])
    ia.set_ylabel(ylabel, fontsize=6.5, labelpad=1.5)
    ia.tick_params(axis="both", length=1.6, width=0.5, pad=1.2)
    for s in ("top", "right"):
        ia.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ia.spines[s].set_linewidth(0.6)
        ia.spines[s].set_color(EDGE)
    ia.set_facecolor("none")
    ia.patch.set_alpha(0)
    return ia


def domain_zone(x, y, w, h, name, seed):
    # zone background + header
    header_box(x, y, w, h, f"Domain {name}", hh=2.9, body_fc=ZONE, z=2)
    m = 1.0
    ix, iw = x + m, w - 2 * m
    top = y + h - 2.9 - m
    fv_h = 8.0
    # the two histogram panels share the remaining height equally
    hs_h = (top - fv_h - 2 * m - (y + m)) / 2.0
    nd_h = hs_h
    # 1. feature vectors
    sub_box(ix, top - fv_h, iw, fv_h, "Feature vectors")
    feature_dots(ix + 0.8, top - fv_h + 0.6, iw - 1.6, fv_h - 3.2)
    # 2. histogram
    hs_top = top - fv_h - m
    sub_box(ix, hs_top - hs_h, iw, hs_h, "50-bin marginal histogram")
    hist_inset(ix + 4.6, hs_top - hs_h + 3.9, iw - 5.6, hs_h - 7.1,
               seed, "Frequency", normalised=False)
    # 3. normalised distribution
    nd_top = hs_top - hs_h - m
    sub_box(ix, nd_top - nd_h, iw, nd_h, f"Normalized distribution {name}")
    hist_inset(ix + 5.6, nd_top - nd_h + 3.9, iw - 6.6, nd_h - 7.3,
               seed, "Probability", normalised=True)
    return nd_top - nd_h / 2   # y level of the normalised-distribution panel


def arrow(x0, y0, x1, y1, z=6):
    a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                        mutation_scale=9, lw=LW, color=EDGE,
                        shrinkA=0, shrinkB=0, zorder=z)
    ax.add_patch(a)


# ---------------------------------------------------------------- layout ---
M = 1.0                        # outer margin
FULL_W = W - 2 * M

# 1. Input domain pair -------------------------------------------------------
y_in_h = 7.0
y_in = H - M - y_in_h
header_box(M, y_in, FULL_W, y_in_h, "Input Domain Pair",
           body_lines=[(r"$D_i \;\leftrightarrow\; D_j$",
                        dict(fontsize=10.5, fontweight="bold"))],
           hh=2.9)

# 2. Deep feature source -----------------------------------------------------
y_df_h = 6.4
y_df = y_in - M - y_df_h
header_box(M, y_df, FULL_W, y_df_h, "Deep Feature Source",
           body_lines=[("ResNet-50 deep features (2048-D)", dict(fontsize=8))],
           hh=2.9)

# 4./5. Output + footnote (computed first so the middle band fills the gap) --
fn_h = 3.6
y_fn = M
out_h = 8.6
y_out = y_fn + fn_h + 1.4

# 3. Middle band -------------------------------------------------------------
y_mid = y_out + out_h + M
mid_h = y_df - M - y_mid
zone_w = 33.0
kl_w = 26.0
kl_x = (W - kl_w) / 2

y_nd_P = domain_zone(M, y_mid, zone_w, mid_h, "P", seed=7)
y_nd_Q = domain_zone(W - M - zone_w, y_mid, zone_w, mid_h, "Q", seed=11)

# KL divergence box
header_box(kl_x, y_mid, kl_w, mid_h, "KL Divergence", hh=2.9,
           body_fc=BODY_W, z=2)
kl_cx = kl_x + kl_w / 2
ax.text(kl_cx, y_mid + mid_h * 0.60, r"$\mathbf{P \;\|\; Q}$",
        ha="center", va="center", fontsize=22, color="#1A1A1A", zorder=5)
ax.text(kl_cx, y_mid + mid_h * 0.38, "Asymmetric comparison",
        ha="center", va="center", fontsize=8, color="#1A1A1A", zorder=5)
ax.text(kl_cx, y_mid + mid_h * 0.30, "Directional marginal shift",
        ha="center", va="center", fontsize=8, color="#1A1A1A", zorder=5)

# connectors: normalised distributions -> KL box
arrow(M + zone_w, y_nd_P, kl_x, y_nd_P)
arrow(W - M - zone_w, y_nd_Q, kl_x + kl_w, y_nd_Q)

# 4. Output (accent) ---------------------------------------------------------
header_box(M, y_out, FULL_W, out_h, "Output", hh=2.9, head_fc=ACCENT,
           body_fc=BODY_W,
           body_lines=[("Marginal-distribution asymmetry score",
                        dict(fontsize=8, fontweight="bold", color=ACCENT)),
                       ("Sensitive to directional marginal shift",
                        dict(fontsize=8))])
# accent outline for the output box
box(M, y_out, FULL_W, out_h, fc="none", ec=ACCENT, lw=1.0, z=4)

# 5. Footnote ----------------------------------------------------------------
fn_text = ("Implementation: 50-bin histogram, probability normalisation, "
           r"$\varepsilon$-smoothing")
fn_w = 62.0
box((W - fn_w) / 2, y_fn, fn_w, fn_h, fc=BODY_G, ec=EDGE, ls=(0, (3, 2)),
    style="square", z=2)
ax.text(W / 2, y_fn + fn_h / 2, fn_text, ha="center", va="center",
        fontsize=7.2, color="#1A1A1A", zorder=3)

# ------------------------------------------------------------------ save ---
os.makedirs(OUT_DIR, exist_ok=True)
fig.savefig(OUT_PNG, dpi=400, facecolor="white")
fig.savefig(OUT_PDF, facecolor="white")
print("saved:", OUT_PNG)
print("saved:", OUT_PDF)
