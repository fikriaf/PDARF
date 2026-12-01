"""
Figure 4.10 - Quantitative XAI validation: Grad-CAM deletion / insertion curves.
Source: output v6 (utama 1)/results/xai_insertion_deletion.csv
  (a) deletion curves  : P(predicted class) vs fraction of top-saliency pixels removed
  (b) insertion curves : P(predicted class) vs fraction of top-saliency pixels inserted
Best model per panel (lowest AUDC / highest AUIC) drawn in the accent colour.
Writes fig_4_10_insertion_deletion.png (400 dpi) + .pdf to ITJRD_PDARF/figures.
"""
import os, ast
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV    = os.path.join(r"D:\UPJ\SEM 7\Tugas Akhir", "output v6 (utama 1)", "results", "xai_insertion_deletion.csv")
FIGDIR = r"D:/UPJ/SEM 7/Dokumen TA/i Repo Karya Akhir Fikri/1_Naskah_Publikasi/figur-naskah"
NAME   = "fig_4_10_insertion_deletion"

# ---- house style (verbatim from recomputed/make_figures.py) --------------------------------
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
# -------------------------------------------------------------------------------------------

OFFICIAL = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121", "efficientnet_b3": "EfficientNet-B3",
            "vgg16": "VGG-16", "vit_b_16": "ViT-B/16"}
ORDER    = ["resnet50", "densenet121", "efficientnet_b3", "vgg16", "vit_b_16"]
# fixed line style per model (kept identical in both panels); colour is assigned per panel
LS       = {"resnet50": "-", "densenet121": "-", "efficientnet_b3": "--", "vgg16": "-.", "vit_b_16": ":"}
GREYS    = [INK, G1, G2, G3]          # for the four non-best models, in ORDER


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("  saved", name)


def panel_label(ax, s, y=1.04):
    ax.text(-0.14, y, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")


def parse_curve(s):
    return np.asarray(ast.literal_eval(s), dtype=float)


def main():
    df = pd.read_csv(CSV)
    gc = df[df["method"] == "GradCAM"].set_index("model")
    curves = {m: (parse_curve(gc.loc[m, "del_p"]), parse_curve(gc.loc[m, "ins_p"])) for m in ORDER}
    n = len(curves[ORDER[0]][0])
    x = np.linspace(0, 1, n)

    # sanity: recompute AUC (trapezoid on the unit interval) and compare with stored values
    print("model            AUDC(csv)  AUDC(trapz)  AUIC(csv)  AUIC(trapz)")
    for m in ORDER:
        d, i = curves[m]
        print(f"{OFFICIAL[m]:16s} {gc.loc[m,'AUDC']:.4f}     {np.trapezoid(d, x):.4f}       "
              f"{gc.loc[m,'AUIC']:.4f}     {np.trapezoid(i, x):.4f}")

    best_del = gc["AUDC"].astype(float).idxmin()     # lowest AUDC is best
    best_ins = gc["AUIC"].astype(float).idxmax()     # highest AUIC is best
    print("best deletion :", OFFICIAL[best_del], " best insertion:", OFFICIAL[best_ins])

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.02, wspace=0.10)

    spec = [("(a)", 0, "AUDC", best_del, "Fraction of top-saliency pixels removed", "lower is better"),
            ("(b)", 1, "AUIC", best_ins, "Fraction of top-saliency pixels inserted", "higher is better")]
    for ax, (lab, k, metric, best, xlabel, note) in zip(axes, spec):
        greys = iter(GREYS)
        handles = []
        for m in ORDER:
            y = curves[m][k]
            val = float(gc.loc[m, metric])
            is_best = (m == best)
            col = ACC if is_best else next(greys)
            h, = ax.plot(x, y, ls=LS[m], color=col, lw=1.5 if is_best else 1.0,
                         marker="o", ms=2.6 if is_best else 2.0, mfc=col, mec=col,
                         zorder=4 if is_best else 3, solid_capstyle="round",
                         label=f"{OFFICIAL[m]} ({val:.3f})")
            handles.append(h)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"])
        ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1"])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Probability of predicted class")
        ax.tick_params(length=3, width=0.7)
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2,
                  handlelength=2.2, handletextpad=0.6, columnspacing=1.2, labelspacing=0.3,
                  borderaxespad=0.0, title=f"{metric} in parentheses ({note})",
                  title_fontsize=7.5, alignment="left")
        panel_label(ax, lab)

    save(fig, NAME)


if __name__ == "__main__":
    os.makedirs(FIGDIR, exist_ok=True)
    main()
