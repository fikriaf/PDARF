"""Shared grayscale drawing helpers for the PDARF methodology diagrams.

Palette is grayscale only: no hue anywhere. Emphasis is carried by tone and
line weight, which is what the target journals expect and what survives a
black-and-white print.
"""
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

INK   = "#1A1A1A"
EDGE  = "#3D3D3D"
HEAD  = "#3D3D3D"      # dark header strip, white text
BODY  = "#F2F2F2"
ZONE  = "#F7F7F7"
EMPH  = "#2A2A2A"      # strongest tone: terminal / output blocks
TINT  = "#E0E0E0"
MUTED = "#6E6E6E"
# three tones for the severity clusters (light -> dark)
TONES = ["#8A8A8A", "#5C5C5C", "#2E2E2E"]
FILLS = ["#EDEDED", "#DCDCDC", "#C6C6C6"]


def canvas(W, H, fig_w=7.1):
    fig = plt.figure(figsize=(fig_w, fig_w * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    ax.set_aspect("equal"); ax.set_axis_off()
    return fig, ax


def box(ax, x0, y0, x1, y1, fill="white", edge=EDGE, lw=0.8, ls="-", r=0.9, z=1):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle=f"round,pad=0.02,rounding_size={r}",
                                fc=fill, ec=edge, lw=lw, ls=ls, zorder=z))


def sqbox(ax, x0, y0, x1, y1, fill="white", edge=EDGE, lw=0.8, ls="-", z=1):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="square,pad=0",
                                fc=fill, ec=edge, lw=lw, ls=ls, zorder=z))


def headed(ax, x0, y0, x1, y1, title, hh=4.2, head=HEAD, fill="white",
           fs=8.0, lw=0.8, z=1):
    """Rounded body with a dark header strip carrying a white bold title."""
    box(ax, x0, y0, x1, y1, fill=fill, lw=lw, z=z)
    sqbox(ax, x0 + 0.25, y1 - hh, x1 - 0.25, y1 - 0.25, fill=head, edge=head, lw=lw, z=z + 0.5)
    ax.text((x0 + x1) / 2, y1 - hh / 2 - 0.15, title, ha="center", va="center",
            fontsize=fs, fontweight="bold", color="white", zorder=z + 2)
    return y1 - hh          # top of the body area


def txt(ax, x, y, s, fs=7.4, bold=False, color=INK, ha="center", va="center",
        wrap=None, z=5, lsp=1.25, italic=False):
    if wrap:
        s = "\n".join(textwrap.wrap(s, wrap))
    return ax.text(x, y, s, fontsize=fs, fontweight="bold" if bold else "normal",
                   style="italic" if italic else "normal",
                   color=color, ha=ha, va=va, zorder=z, linespacing=lsp)


def bullets(ax, x, y_top, items, fs=7.2, dy=3.1, wrap=None, z=5):
    """Left-aligned bullet list; returns the y of the last line."""
    y = y_top
    for it in items:
        lines = textwrap.wrap(it, wrap) if wrap else [it]
        ax.text(x, y, "\u2022", fontsize=fs, color=INK, ha="left", va="top", zorder=z)
        ax.text(x + 2.0, y, "\n".join(lines), fontsize=fs, color=INK,
                ha="left", va="top", zorder=z, linespacing=1.25)
        y -= dy * len(lines)
    return y


def arrow(ax, p0, p1, lw=0.85, ms=8.5, z=3, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms,
                                 color=EDGE, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=z))


def line(ax, p0, p1, lw=0.85, z=2, ls="-"):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], lw=lw, color=EDGE, ls=ls, zorder=z,
            solid_capstyle="butt")


def save(fig, name, figdir=r"D:\UPJ\SEM 7\Dokumen TA\i Repo Karya Akhir Fikri\1_Naskah_Publikasi\figur-naskah"):
    import os
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(figdir, f"{name}.{ext}"), dpi=400,
                    facecolor="white", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)
