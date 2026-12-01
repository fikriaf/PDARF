"""
Figure 4.5 - Source-domain (test split) confusion matrices for the five backbones.
Reads calib/<model>_test_logits.npz (keys: logits, y_true; class order
D1_Normal=0, D2_Non_COVID_Pneumonia=1, D3_COVID_19=2). Prediction = argmax of the
raw logits (temperature scaling is monotone per-sample, so it does not change argmax).
Rows are row-normalised (recall per true class); cell text = percentage with the raw
count beneath. Writes ITJRD_PDARF/figures/fig_4_5_cm_source.{png,pdf}
"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT   = r"D:\UPJ\SEM 7\Tugas Akhir"
CALIB  = os.path.join(ROOT, "output_v7_extension (utama 2)", "recomputed", "calib")
FIGDIR = r"D:/UPJ/SEM 7/Dokumen TA/i Repo Karya Akhir Fikri/1_Naskah_Publikasi/figur-naskah"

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

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("  saved", name)

def panel_label(ax, s, y=1.04):
    ax.text(-0.14, y, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

MODELS = [("resnet50", "ResNet-50"), ("densenet121", "DenseNet-121"), ("efficientnet_b3", "EfficientNet-B3"),
          ("vgg16", "VGG-16"), ("vit_b_16", "ViT-B/16")]
CLASSES = ["Normal", "Non-COVID", "COVID-19"]
K = len(CLASSES)

def confusion(y_true, y_pred, k=K):
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm

def main():
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.9), sharey=True)
    for i, ((key, name), ax) in enumerate(zip(MODELS, axes)):
        d = np.load(os.path.join(CALIB, f"{key}_test_logits.npz"))
        logits, y = d["logits"].astype(np.float64), d["y_true"].astype(int)
        y_hat = logits.argmax(1)
        cm = confusion(y, y_hat)
        row = cm / cm.sum(1, keepdims=True)

        ax.imshow(row, cmap="Greys", vmin=0, vmax=1, interpolation="nearest", aspect="equal")
        for r in range(K):
            for c in range(K):
                col = "white" if row[r, c] > 0.55 else INK
                sub = "white" if row[r, c] > 0.55 else G1
                ax.text(c, r - 0.13, f"{100 * row[r, c]:.1f}%", ha="center", va="center",
                        fontsize=6.8, color=col, fontweight="bold" if r == c else "normal")
                ax.text(c, r + 0.24, f"n = {cm[r, c]}", ha="center", va="center", fontsize=5.4, color=sub)

        ax.set_xticks(range(K)); ax.set_yticks(range(K))
        ax.set_xticklabels(CLASSES, rotation=40, ha="right", rotation_mode="anchor", fontsize=7.5)
        ax.set_yticklabels(CLASSES, fontsize=7.5)
        ax.tick_params(length=0, pad=2)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(G3)
        ax.set_xlabel("Predicted", labelpad=2)
        ax.set_title(name, pad=4)
        panel_label(ax, f"({chr(97 + i)})", y=1.06)

        # dominant confusion (largest off-diagonal cell, by count)
        off = cm.copy(); np.fill_diagonal(off, -1)
        r, c = np.unravel_index(off.argmax(), off.shape)
        acc = np.trace(cm) / cm.sum()
        print(f"{name:16s} acc={100 * acc:5.2f}%  dominant confusion: true {CLASSES[r]} -> pred {CLASSES[c]} "
              f"n={cm[r, c]} ({100 * row[r, c]:.1f}% of {CLASSES[r]} row)  | cm=\n{cm}")

    axes[0].set_ylabel("True", labelpad=2)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.86, bottom=0.30, wspace=0.10)
    save(fig, "fig_4_5_cm_source")

if __name__ == "__main__":
    main()
