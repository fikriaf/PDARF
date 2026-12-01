"""
Fig. 4.9 - XAI localisation metrics vs lung mask (IoU, JSD) as method x model matrices.
Source : output v6 (utama 1)/results/xai_iou_jsd.csv
Data hygiene: the CSV files three SHAP variants under the single label "SHAP".
  - the first five SHAP rows (one per model) are DeepExplainer with IDENTICAL
    IoU = 0.0000 / JSD = 0.4679 across all models (degenerate computation);
  - the last two SHAP rows (ResNet-50, DenseNet-121) are GradientExplainer.
They are split here into "SHAP (Deep)" and "SHAP (Gradient)" and never double counted.
LIME exists for ResNet-50 and DenseNet-121 only; Grad-CAM for all five models.
Usage: python fig_4_9_xai_iou_jsd.py
Writes PNG (400 dpi) + PDF (fonttype 42) to ITJRD_PDARF/figures/fig_4_9_xai_iou_jsd.{png,pdf}
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

CSV    = r"D:\UPJ\SEM 7\Tugas Akhir\output v6 (utama 1)\results\xai_iou_jsd.csv"
FIGDIR = r"D:/UPJ/SEM 7/Dokumen TA/i Repo Karya Akhir Fikri/1_Naskah_Publikasi/figur-naskah"
NAME   = "fig_4_9_xai_iou_jsd"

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
plt.rcParams["hatch.linewidth"] = 0.5

MODELS  = [("resnet50", "ResNet-50"), ("densenet121", "DenseNet-121"),
           ("efficientnet_b3", "EfficientNet-B3"), ("vgg16", "VGG-16"), ("vit_b_16", "ViT-B/16")]
METHODS = ["Grad-CAM", "LIME", "SHAP (Gradient)", "SHAP (Deep)"]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("  saved", name)


def panel_label(ax, s, x=-0.14, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")


# ───────────────────────────────────────────────────────────── data
def load():
    df = pd.read_csv(CSV)
    df["method"] = df["method"].replace({"GradCAM": "Grad-CAM"})
    # Split the ambiguous "SHAP" label by order of appearance per model:
    # first occurrence -> DeepExplainer (degenerate block), second -> GradientExplainer.
    seen, lab = {}, []
    for _, r in df.iterrows():
        if r["method"] == "SHAP":
            n = seen.get(r["model"], 0); seen[r["model"]] = n + 1
            lab.append("SHAP (Deep)" if n == 0 else "SHAP (Gradient)")
        else:
            lab.append(r["method"])
    df["method"] = lab

    # Hygiene assertions - fail loudly if the CSV structure changes.
    deep = df[df.method == "SHAP (Deep)"]
    grad = df[df.method == "SHAP (Gradient)"]
    lime = df[df.method == "LIME"]
    gcam = df[df.method == "Grad-CAM"]
    assert len(deep) == 5 and set(deep.model) == {m for m, _ in MODELS}, "SHAP (Deep) should cover 5 models"
    assert deep.IoU.nunique() == 1 and deep.JSD.nunique() == 1, "SHAP (Deep) block expected to be degenerate"
    assert abs(deep.IoU.iloc[0]) < 1e-9 and abs(deep.JSD.iloc[0] - 0.4679) < 1e-6, "unexpected SHAP (Deep) values"
    assert set(grad.model) == {"resnet50", "densenet121"}, "SHAP (Gradient) should be ResNet-50 + DenseNet-121"
    assert set(lime.model) == {"resnet50", "densenet121"}, "LIME should be ResNet-50 + DenseNet-121"
    assert len(gcam) == 5, "Grad-CAM should cover 5 models"
    assert not df.duplicated(["model", "method"]).any(), "duplicate (model, method) after split"
    assert len(df) == 14
    return df


def matrix(df, col):
    piv = df.pivot(index="method", columns="model", values=col)
    return piv.reindex(index=METHODS, columns=[m for m, _ in MODELS]).to_numpy(dtype=float)


# ───────────────────────────────────────────────────────────── plotting
def heat(fig, ax, M, cbar_label):
    nrow, ncol = M.shape
    vmin, vmax = float(np.nanmin(M)), float(np.nanmax(M))
    cmap = plt.get_cmap("Greys").copy(); cmap.set_bad("white")
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=vmin, vmax=vmax,
                   aspect="auto", interpolation="nearest", zorder=0)
    for i in range(nrow):
        for j in range(ncol):
            v = M[i, j]
            if np.isnan(v):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor=G3,
                                       hatch="////", linewidth=0, zorder=2))
                ax.text(j, i, "\u2014", ha="center", va="center", fontsize=8, color=G2, zorder=3)
            else:
                t = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.0
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.5,
                        color="white" if t > 0.55 else INK, zorder=3)
    # cell separators + outer frame (light hairlines so white cells keep their outline; not a data grid)
    for k in range(1, ncol):
        ax.axvline(k - 0.5, color=G4, lw=0.8, zorder=4)
    for k in range(1, nrow):
        ax.axhline(k - 0.5, color=G4, lw=0.8, zorder=4)
    ax.add_patch(Rectangle((-0.5, -0.5), ncol, nrow, facecolor="none", edgecolor=G3,
                           linewidth=0.7, zorder=5, clip_on=False))
    ax.set_xlim(-0.5, ncol - 0.5); ax.set_ylim(nrow - 0.5, -0.5)
    ax.set_xticks(range(ncol))
    ax.set_xticklabels([n for _, n in MODELS], rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(nrow)); ax.set_yticklabels(METHODS)
    ax.tick_params(which="both", length=0, pad=3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Model")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04)
    cb.locator = MaxNLocator(4); cb.update_ticks()
    cb.ax.tick_params(labelsize=7.5, width=0.7, length=2.5)
    cb.outline.set_linewidth(0.7)
    cb.set_label(cbar_label, fontsize=8)
    return im


def main():
    df = load()
    IOU, JSD = matrix(df, "IoU"), matrix(df, "JSD")

    # constrained layout keeps colourbar labels and panel labels inside the 6.6 in canvas
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.06, hspace=0.0)
    heat(fig, axes[0], IOU, "IoU vs lung mask\n(higher is better)")
    heat(fig, axes[1], JSD, "JSD vs lung mask\n(lower is better)")
    axes[0].set_ylabel("Attribution method")
    panel_label(axes[0], "(a)", x=-0.40)
    panel_label(axes[1], "(b)", x=-0.10)
    save(fig, NAME)

    # ---- numbers for the caption / text
    names = dict(MODELS)
    df["Model"] = df.model.map(names)
    best = df.loc[df.IoU.idxmax()]
    print("\nBest by IoU :", best.method, best.Model, f"IoU={best.IoU:.4f} JSD={best.JSD:.4f}")
    vit = df[(df.model == "vit_b_16") & (df.method == "Grad-CAM")].iloc[0]
    print("ViT Grad-CAM:", f"IoU={vit.IoU:.4f} JSD={vit.JSD:.4f}")
    d = df[df.method == "SHAP (Deep)"]
    print("SHAP (Deep) :", f"IoU={d.IoU.iloc[0]:.4f} JSD={d.JSD.iloc[0]:.4f} identical across", len(d), "models")
    print("\nFull table:")
    print(df.pivot(index="method", columns="Model", values="IoU").reindex(index=METHODS, columns=[n for _, n in MODELS]).round(4).to_string())
    print(df.pivot(index="method", columns="Model", values="JSD").reindex(index=METHODS, columns=[n for _, n in MODELS]).round(4).to_string())


if __name__ == "__main__":
    main()
