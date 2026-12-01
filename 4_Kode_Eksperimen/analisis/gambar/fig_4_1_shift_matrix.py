"""
Figure 4.1 - Distribution-shift quantification: three symmetric 4x4 matrices
(FRD, KL divergence, MMD) over domains D1..D4.
Data : output v6 (utama 1)/results/shift_metrics_all_pairs.csv
Out  : ITJRD_PDARF/figures/fig_4_1_shift_matrix.{png,pdf}
Usage: python fig_4_1_shift_matrix.py
"""
import os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from mpl_toolkits.axes_grid1 import make_axes_locatable

ROOT   = r"D:\UPJ\SEM 7\Tugas Akhir"
CSV    = os.path.join(ROOT, "output v6 (utama 1)", "results", "shift_metrics_all_pairs.csv")
FIGDIR = r"D:/UPJ/SEM 7/Dokumen TA/i Repo Karya Akhir Fikri/1_Naskah_Publikasi/figur-naskah"
NAME   = "fig_4_1_shift_matrix"

# ---- house style (verbatim from recomputed/make_figures.py, lines 20-32) ----
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.titleweight": "normal", "axes.titlepad": 6, "legend.frameon": False,
    "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
})
INK, G1, G2, G3, G4 = "#1F1F1F", "#3D3D3D", "#8A8A8A", "#C4C4C4", "#E6E6E6"
ACC, ACC_L = "#1B5566", "#9DC3CE"
SEV_COL = {"Residual": ACC, "Transitional": G2, "Acute": G1}
SEV_ORD = ["Residual", "Transitional", "Acute"]
# -----------------------------------------------------------------------------

DOMS  = ["D1", "D2", "D3", "D4"]
FULL  = {"D1": "Normal", "D2": "Non-COVID Pneumonia", "D3": "COVID-19", "D4": "MIDRC"}
CMAP  = "cividis"

def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("  saved", name)

def panel_label(ax, s, y=1.04):
    ax.text(-0.14, y, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

def load_matrices():
    df = pd.read_csv(CSV)
    mats = {m: np.full((4, 4), np.nan) for m in ("FRD", "KL", "MMD")}
    for _, r in df.iterrows():
        ids = re.findall(r"\bD([1-4])\b", str(r["Pair"]))
        if len(ids) != 2:
            raise ValueError(f"Cannot parse pair: {r['Pair']!r}")
        i, j = int(ids[0]) - 1, int(ids[1]) - 1
        for m in mats:
            mats[m][i, j] = mats[m][j, i] = float(r[m])
    return mats

def report(mats):
    iu = np.triu_indices(4, k=1)
    out = {}
    for m, M in mats.items():
        vals = M[iu]
        k_max, k_min = int(np.argmax(vals)), int(np.argmin(vals))
        pmax = (DOMS[iu[0][k_max]], DOMS[iu[1][k_max]])
        pmin = (DOMS[iu[0][k_min]], DOMS[iu[1][k_min]])
        out[m] = dict(max=vals[k_max], max_pair=pmax, min=vals[k_min], min_pair=pmin)
        print(f"{m:4s} max {vals[k_max]:.6f} {pmax}  |  min {vals[k_min]:.6f} {pmin}")
        order = np.argsort(vals)
        print("     ascending:", ", ".join(f"{DOMS[iu[0][k]]}-{DOMS[iu[1][k]]}={vals[k]:.4f}" for k in order))
    return out

def draw_matrix(ax, M, label, fmt):
    off = ~np.eye(4, dtype=bool)
    vmin, vmax = np.nanmin(M[off]), np.nanmax(M[off])
    Mm = np.ma.masked_where(~off, M)
    cmap = plt.get_cmap(CMAP).copy(); cmap.set_bad("white")
    im = ax.imshow(Mm, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
    # cell annotations, text colour flips on cell luminance so it reads on any cell
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            rgb = to_rgb(cmap((M[i, j] - vmin) / (vmax - vmin)))
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7.5,
                    color=("white" if lum < 0.5 else INK))
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(DOMS); ax.set_yticklabels(DOMS)
    ax.tick_params(length=0)
    ax.set_xlabel("Domain"); ax.set_ylabel("Domain")
    for s in ("left", "bottom"):
        ax.spines[s].set_color(G3)
    # horizontal colourbar of the same width as the matrix, below the x-axis label
    div = make_axes_locatable(ax)
    cax = div.append_axes("bottom", size="6%", pad=0.42)
    cb = plt.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([vmin, (vmin + vmax) / 2, vmax])
    cb.set_ticklabels([fmt.format(vmin), fmt.format((vmin + vmax) / 2), fmt.format(vmax)])
    cb.ax.tick_params(labelsize=7, length=2, width=0.6, pad=2)
    cb.outline.set_linewidth(0.7)
    cb.set_label(label, fontsize=8, labelpad=3)
    return im

def main():
    mats = load_matrices()
    report(mats)

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.04, top=0.92, wspace=0.38)

    panels = [("FRD", "(a)", "FRD", "{:.4f}"),
              ("KL",  "(b)", "KL divergence", "{:.4f}"),
              ("MMD", "(c)", "MMD", "{:.4f}")]
    for ax, (key, lab, cbl, fmt) in zip(axes, panels):
        draw_matrix(ax, mats[key], cbl, fmt)
        panel_label(ax, lab, y=1.03)

    save(fig, NAME)

if __name__ == "__main__":
    main()
