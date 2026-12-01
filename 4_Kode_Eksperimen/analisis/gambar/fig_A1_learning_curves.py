"""
Appendix figure A1: training dynamics of the five backbones (v6 run).
  (a) validation loss vs epoch
  (b) train - val accuracy gap vs epoch (overfitting gap)
Line ends = early-stopping epoch (patience 7 on val loss, see v6 cell 15).
Source: output v6 (utama 1)/results/train_history.pkl
Writes fig_A1_learning_curves.{png,pdf} to ITJRD_PDARF/figures/.
"""
import os, pickle
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT   = r"D:\UPJ\SEM 7\Tugas Akhir"
HIST   = os.path.join(ROOT, "output v6 (utama 1)", "results", "train_history.pkl")
FIGDIR = r"D:/UPJ/SEM 7/Dokumen TA/i Repo Karya Akhir Fikri/1_Naskah_Publikasi/figur-naskah"
NAME   = "fig_A1_learning_curves"

# ── house style (verbatim from make_figures.py lines 20-32) ───────────────────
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

def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("  saved", name)

def panel_label(ax, s, x=-0.17, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

# ── data ──────────────────────────────────────────────────────────────────────
# pickle is the project's own training artifact written by v6 cell 15 (trusted local file)
with open(HIST, "rb") as f:
    H = pickle.load(f)

OFFICIAL = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121", "efficientnet_b3": "EfficientNet-B3",
            "vgg16": "VGG-16", "vit_b_16": "ViT-B/16"}
ORDER = ["resnet50", "densenet121", "efficientnet_b3", "vgg16", "vit_b_16"]
PATIENCE = 7

# accent = model with best FINAL val acc
final_va = {m: H[m]["val_acc"][-1] for m in ORDER}
best_model = max(final_va, key=final_va.get)

# grey shades + dash patterns for the four non-accent models (shade AND dash differ, print-safe)
grey_styles = [(INK, "-", "s"), (G1, (0, (3.5, 1.5)), "^"), (G2, "-", "D"), (G1, (0, (0.9, 1.6)), "v")]
# per-shape marker size so every end marker carries the same visual weight (triangles/diamonds look smaller)
MS = {"o": 5.2, "s": 4.8, "D": 4.4, "^": 6.0, "v": 6.0}
STYLE = {}
gi = 0
for m in ORDER:
    if m == best_model:
        STYLE[m] = dict(color=ACC, ls="-", marker="o", lw=1.5, z=5)
    else:
        c, ls, mk = grey_styles[gi]; gi += 1
        STYLE[m] = dict(color=c, ls=ls, marker=mk, lw=1.1, z=3)

# ── numbers ───────────────────────────────────────────────────────────────────
rows = []
for m in ORDER:
    h  = H[m]
    vl = np.asarray(h["val_loss"]); va = np.asarray(h["val_acc"]); ta = np.asarray(h["train_acc"])
    n  = len(vl)
    ck = int(vl.argmin()) + 1                      # checkpoint epoch (min val loss)
    es = (ck + PATIENCE == n)                      # stopped by patience?
    rows.append((OFFICIAL[m], n, ck, es, float(vl.min()), float(va.max()), int(va.argmax()) + 1,
                 float(va[-1]), float(ta[-1] - va[-1])))
print(f"{'model':16s} {'epochs':>6s} {'ckpt_ep':>7s} {'early_stop':>10s} {'min_val_loss':>12s} "
      f"{'best_val_acc':>12s} {'@ep':>4s} {'final_val_acc':>13s} {'final_gap':>9s}")
for r in rows:
    print(f"{r[0]:16s} {r[1]:6d} {r[2]:7d} {str(r[3]):>10s} {r[4]:12.4f} {r[5]:12.4f} {r[6]:4d} {r[7]:13.4f} {r[8]:+9.4f}")
print("accent model (best final val acc):", OFFICIAL[best_model])

# ── figure ────────────────────────────────────────────────────────────────────
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.6, 2.65))
fig.subplots_adjust(wspace=0.32, left=0.09, right=0.99, top=0.9, bottom=0.17)

def plot_series(ax, m, y, scale=1.0):
    st = STYLE[m]
    ep = np.arange(1, len(y) + 1)
    ax.plot(ep, y * scale, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["z"],
            solid_capstyle="round", dash_capstyle="round")
    # early-stopping epoch marker at the end of the line
    # white halo (mec) separates the marker from any line crossing the same spot
    ax.plot(ep[-1], y[-1] * scale, marker=st["marker"], ms=MS[st["marker"]], mfc=st["color"], mec="white",
            mew=1.0, ls="none", zorder=10, clip_on=False)

# (a) validation loss
for m in ORDER:
    plot_series(ax_a, m, np.asarray(H[m]["val_loss"]))
ax_a.set_xlabel("Epoch")
ax_a.set_ylabel("Validation loss")
ax_a.set_xlim(0.5, 18.8)
ax_a.set_xticks([1, 5, 10, 15, 18])
ax_a.set_ylim(0.03, 0.195)
ax_a.set_yticks([0.05, 0.10, 0.15])
panel_label(ax_a, "(a)")

# legend: line + end marker per model, upper right (empty region: losses have converged)
handles = [Line2D([0], [0], color=STYLE[m]["color"], ls=STYLE[m]["ls"], lw=STYLE[m]["lw"],
                  marker=STYLE[m]["marker"], ms=MS[STYLE[m]["marker"]] * 0.9, mfc=STYLE[m]["color"],
                  mec="white", mew=0.9)
           for m in ORDER]
ax_a.legend(handles, [OFFICIAL[m] for m in ORDER], loc="upper right", bbox_to_anchor=(1.01, 1.02),
            handlelength=2.6, labelspacing=0.3, borderaxespad=0.2)

# (b) train - val accuracy gap (percentage points)
ax_b.axhline(0, color=G3, lw=0.6, zorder=1)
for m in ORDER:
    gap = np.asarray(H[m]["train_acc"]) - np.asarray(H[m]["val_acc"])
    plot_series(ax_b, m, gap, scale=100.0)
ax_b.set_xlabel("Epoch")
ax_b.set_ylabel("Train \u2212 val accuracy (pp)")
ax_b.set_xlim(0.5, 18.8)
ax_b.set_xticks([1, 5, 10, 15, 18])
ax_b.set_ylim(-14.5, 5.5)
ax_b.set_yticks([-10, -5, 0, 5])
panel_label(ax_b, "(b)")

save(fig, NAME)
