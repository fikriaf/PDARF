"""
Redesigned methodology diagrams for the three distribution-shift metrics.
Q1/Q2 house style: landscape, grayscale only, minimal text, no decorative fills.
Outputs fig_3_3_FRD_scheme, fig_3_4_KL_divergence, fig_3_5_MMD_scheme (PNG 400 dpi + PDF).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIGDIR = r"D:\UPJ\SEM 7\Dokumen TA\i Repo Karya Akhir Fikri\1_Naskah_Publikasi\figur-naskah"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
})

INK   = "#1A1A1A"   # borders, arrows, primary text
MUTED = "#6E6E6E"   # secondary text
FILL  = "#FFFFFF"   # ordinary box
OUT   = "#DCDCDC"   # output box (the only tonal emphasis)

BW, BH = 0.150, 0.260          # default box size in axes fraction


def box(ax, x, y, label, sub=None, w=BW, h=BH, fill=FILL, lw=0.9, fs=7.6):
    """Rounded rectangle centred on (x, y) with a short label and optional small sub-label."""
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        linewidth=lw, edgecolor=INK, facecolor=fill, zorder=3))
    if sub:
        ax.text(x, y + 0.038, label, ha="center", va="center", fontsize=fs, color=INK, zorder=4)
        ax.text(x, y - 0.052, sub, ha="center", va="center", fontsize=6.3, color=MUTED, zorder=4)
    else:
        ax.text(x, y, label, ha="center", va="center", fontsize=fs, color=INK, zorder=4)
    return x - w / 2, x + w / 2


def arrow(ax, p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle="-|>", mutation_scale=7.5, linewidth=0.85,
        color=INK, shrinkA=0, shrinkB=0, zorder=2,
        connectionstyle=f"arc3,rad={rad}"))


def canvas(w=7.2, h=2.05):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax


def note(ax, text):
    ax.text(0.5, 0.045, text, ha="center", va="center", fontsize=6.3, color=MUTED)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


# ─────────────────────────────────────────────────────────── FRD
def frd():
    fig, ax = canvas()
    yA, yB, yM = 0.755, 0.245, 0.50
    xs = [0.085, 0.275, 0.465, 0.675, 0.895]

    for y, tag in ((yA, "A"), (yB, "B")):
        l0, r0 = box(ax, xs[0], y, f"Domain {tag}")
        l1, r1 = box(ax, xs[1], y, "Radiomic", "21-D")
        l2, r2 = box(ax, xs[2], y, rf"$\mu_{tag},\ \Sigma_{tag}$")
        arrow(ax, (r0, y), (l1, y))
        arrow(ax, (r1, y), (l2, y))

    l3, r3 = box(ax, xs[3], yM, "Fréchet", "distance", h=0.36)
    arrow(ax, (xs[2] + BW / 2, yA), (l3, yM + 0.070))
    arrow(ax, (xs[2] + BW / 2, yB), (l3, yM - 0.070))

    l4, _ = box(ax, xs[4], yM, "FRD", "shift score", fill=OUT, lw=1.2)
    arrow(ax, (r3, yM), (l4, yM))

    save(fig, "fig_3_3_FRD_scheme")


# ─────────────────────────────────────────────────────────── KL
def kl():
    fig, ax = canvas()
    yP, yQ, yM = 0.755, 0.245, 0.50
    xs = [0.080, 0.262, 0.470, 0.680, 0.900]

    lP, rP = box(ax, xs[0], yP, "Domain P")
    lQ, rQ = box(ax, xs[0], yQ, "Domain Q")

    lE, rE = box(ax, xs[1], yM, "ResNet-50", "2048-D", h=0.52)
    arrow(ax, (rP, yP), (lE, yM + 0.095))
    arrow(ax, (rQ, yQ), (lE, yM - 0.095))

    lhP, rhP = box(ax, xs[2], yP, "Histogram", "50 bins")
    lhQ, rhQ = box(ax, xs[2], yQ, "Histogram", "50 bins")
    arrow(ax, (rE, yM + 0.095), (lhP, yP))
    arrow(ax, (rE, yM - 0.095), (lhQ, yQ))

    lK, rK = box(ax, xs[3], yM, r"$D_{\mathrm{KL}}(P\,\|\,Q)$", r"$D_{\mathrm{KL}}(Q\,\|\,P)$", h=0.36)
    arrow(ax, (rhP, yP), (lK, yM + 0.070))
    arrow(ax, (rhQ, yQ), (lK, yM - 0.070))

    lO, _ = box(ax, xs[4], yM, "KL", "symmetrized", fill=OUT, lw=1.2)
    arrow(ax, (rK, yM), (lO, yM))

    save(fig, "fig_3_4_KL_divergence")


# ─────────────────────────────────────────────────────────── MMD
def mmd():
    fig, ax = canvas()
    yP, yQ, yM = 0.755, 0.245, 0.50
    xs = [0.075, 0.250, 0.440, 0.640, 0.885]

    lP, rP = box(ax, xs[0], yP, "Domain P")
    lQ, rQ = box(ax, xs[0], yQ, "Domain Q")

    lE, rE = box(ax, xs[1], yM, "ResNet-50", "2048-D", h=0.52)
    arrow(ax, (rP, yP), (lE, yM + 0.095))
    arrow(ax, (rQ, yQ), (lE, yM - 0.095))

    lR, rR = box(ax, xs[2], yM, "PCA", "32-D", h=0.36)
    arrow(ax, (rE, yM), (lR, yM))

    lKk, rKk = box(ax, xs[3], yM, "RBF kernel", "median heuristic", w=0.175, h=0.36)
    arrow(ax, (rR, yM), (lKk, yM))

    lO, _ = box(ax, xs[4], yM, "MMD", "shift score", fill=OUT, lw=1.2)
    arrow(ax, (rKk, yM), (lO, yM))

    save(fig, "fig_3_5_MMD_scheme")


if __name__ == "__main__":
    frd(); kl(); mmd()
