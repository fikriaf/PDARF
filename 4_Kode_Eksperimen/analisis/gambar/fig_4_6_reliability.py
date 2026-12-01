"""
Figure 4.6 - Reliability diagrams on the source-domain test split, before and after
temperature scaling. Reads calib/<model>_test_logits.npz + calib/calibration_recomputed.csv
(produced by recompute_calibration.py). Calibrated curve = softmax(TRUE logits / T*).
Writes ITJRD_PDARF/figures/fig_4_6_reliability.{png,pdf}
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

MIN_N = 10   # bins with fewer test samples (<0.75% of n=1350) are not drawn: 1-4 sample bins only add noise

def reliability(y_true, prob, n_bins=10, min_n=MIN_N):
    """Per-bin (mean confidence, accuracy, count); same binning rule as cell 25/26; bins with n<min_n skipped."""
    conf = prob.max(1); correct = (prob.argmax(1) == y_true).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() < min_n: continue
        xs.append(conf[m].mean()); ys.append(correct[m].mean()); ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)

def main():
    df = pd.read_csv(os.path.join(CALIB, "calibration_recomputed.csv")).set_index("model")
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.4), sharey=True)
    lo_all = 1.0
    for i, ((key, name), ax) in enumerate(zip(MODELS, axes)):
        d = np.load(os.path.join(CALIB, f"{key}_test_logits.npz"))
        logits, y = d["logits"].astype(np.float64), d["y_true"]
        T = float(df.loc[key, "T_star"])
        p_raw, p_cal = softmax(logits), softmax(logits / T)
        xr, yr, _ = reliability(y, p_raw); xc, yc, _ = reliability(y, p_cal)
        lo_all = min(lo_all, xr.min(), yr.min(), xc.min(), yc.min())

        ax.plot([0, 1], [0, 1], ls=(0, (1.5, 2)), lw=0.8, color=G2, zorder=1)
        ax.plot(xr, yr, "-o", color=G2, lw=1.0, ms=3.0, mfc="white", mew=0.9, zorder=2)
        ax.plot(xc, yc, "-o", color=ACC, lw=1.2, ms=3.2, zorder=3)

        ece_r, ece_c = df.loc[key, "ECE_raw"], df.loc[key, "ECE_cal"]
        # annotation sits between the title and the axes: the plot area is left free of text because
        # under-confident curves occupy the upper-left and ViT's raw curve reaches the lower-left.
        ax.text(0.5, 1.02, f"ECE {ece_r:.3f} \u2192 {ece_c:.3f}\nT = {T:.1f}", transform=ax.transAxes,
                fontsize=7, va="bottom", ha="center", color=G1, linespacing=1.15)
        ax.set_title(name, pad=21)
        panel_label(ax, f"({chr(97+i)})", y=1.215)
        ax.set_xlabel("Confidence")

    lo = np.floor(lo_all * 10) / 10 - 0.02
    for ax in axes:
        ax.set_xlim(lo, 1.02); ax.set_ylim(lo, 1.02)
        ax.set_xticks(np.arange(np.ceil(lo * 10) / 10, 1.001, 0.2)); ax.set_yticks(np.arange(np.ceil(lo * 10) / 10, 1.001, 0.2))
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Accuracy")
    handles = [Line2D([], [], color=G2, marker="o", ms=3, mfc="white", mew=0.9, lw=1.0, label="Raw"),
               Line2D([], [], color=ACC, marker="o", ms=3.2, lw=1.2, label="Calibrated"),
               Line2D([], [], color=G2, ls=(0, (1.5, 2)), lw=0.8, label="Ideal")]
    axes[0].legend(handles=handles, loc="lower right", handlelength=1.6, borderaxespad=0.1, labelspacing=0.25, handletextpad=0.5)
    fig.subplots_adjust(wspace=0.22)
    save(fig, "fig_4_6_reliability")

if __name__ == "__main__":
    main()
