"""
Figure 4.3 -- Multi-architecture performance and cross-domain robustness.
  (a) source-domain (D1-D3, n = 1350) metric matrix per model : F1, MCC, AUC-ROC, Cohen's kappa
      (sensitivity / specificity omitted: on the balanced test set macro sensitivity = accuracy and
       macro specificity = (1 + accuracy)/2, so they add nothing -- AUDIT_FACTS.md, item B)
  (b) target-domain D4 (MIDRC, n = 360, single-class COVID): COVID detection rate h (= hit rate)
      with its 95 % bootstrap CI (n_boot = 500), models sorted by h; integer hit counts annotated.
      The CI is the forest-plot F1-scale CI mapped with h = F1/(2 - F1)  (AUDIT_FACTS.md, item A).
  (c) dumbbell: source F1 (grey) -> D4 F1 (accent, = 2h/(1+h), 95 % CI), same model order as (b).
D4 is single-class: specificity / PPV / MCC / AUC / kappa on D4 are artefacts or undefined and are
deliberately NOT shown anywhere in this figure.
Inputs : output v6 (utama 1)/results/eval_metrics.csv, cohens_kappa.csv ;
         D4 F1 bootstrap CI transcribed from the forest plot (F1 scale, n_boot = 500).
Output : ITJRD_PDARF/figures/fig_4_3_cross_domain.{png,pdf}
Usage  : python fig_4_3_cross_domain.py
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT   = r"D:\UPJ\SEM 7\Tugas Akhir"
RESDIR = os.path.join(ROOT, "output v6 (utama 1)", "results")
FIGDIR = r"D:/UPJ/SEM 7/Dokumen TA/i Repo Karya Akhir Fikri/1_Naskah_Publikasi/figur-naskah"
os.makedirs(FIGDIR, exist_ok=True)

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

NAMES = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121", "efficientnet_b3": "EfficientNet-B3",
         "vgg16": "VGG-16", "vit_b_16": "ViT-B/16"}
N_D4, N_SRC = 360, 1350

# D4 F1 bootstrap 95 % CI (F1 scale, transcribed from the forest plot, n_boot = 500)
CI = [{"model": "resnet50",        "f1": 0.861, "lo": 0.831, "hi": 0.889},
      {"model": "densenet121",     "f1": 0.833, "lo": 0.798, "hi": 0.864},
      {"model": "efficientnet_b3", "f1": 0.918, "lo": 0.896, "hi": 0.938},
      {"model": "vgg16",           "f1": 0.806, "lo": 0.773, "hi": 0.839},
      {"model": "vit_b_16",        "f1": 0.898, "lo": 0.875, "hi": 0.927}]

# ------------------------------------------------------------------ data
ev  = pd.read_csv(os.path.join(RESDIR, "eval_metrics.csv"))
kp  = pd.read_csv(os.path.join(RESDIR, "cohens_kappa.csv"))
src = ev[ev.domain.str.startswith("Source")].set_index("model")
tgt = ev[ev.domain.str.startswith("Target")].set_index("model")
kps = kp[kp.domain.str.startswith("Source")].set_index("model")["Kappa"]
ci  = pd.DataFrame(CI).set_index("model")

def f2h(f): return f / (2.0 - f)          # weighted F1 (single-class set) -> hit rate
def h2f(h): return 2.0 * h / (1.0 + h)    # hit rate -> weighted F1

# D4: the only informative quantity is the hit rate h; F1 is its monotone transform 2h/(1+h)
d4 = pd.DataFrame(index=ci.index)
d4["h"]     = tgt.loc[d4.index, "MIDRC_hit_rate"].values
d4["hits"]  = np.rint(d4["h"] * N_D4).astype(int)
assert np.allclose(d4["hits"] / N_D4, d4["h"], atol=1e-9), "hit rate is not an integer count / 360"
assert np.allclose(h2f(d4["h"]), tgt.loc[d4.index, "F1"].values, atol=1e-6), "D4 F1 != 2h/(1+h)"
assert np.allclose(tgt.loc[d4.index, "Sensitivity"].values, d4["h"], atol=1e-9), "D4 sensitivity != hit rate"
d4["f1"]    = h2f(d4["h"])
d4["f1_lo"], d4["f1_hi"] = ci["lo"], ci["hi"]
d4["h_lo"],  d4["h_hi"]  = f2h(ci["lo"]), f2h(ci["hi"])
assert ((d4.h_lo <= d4.h) & (d4.h <= d4.h_hi)).all(), "point estimate outside the converted CI"

order = d4.sort_values("h", ascending=False).index.tolist()   # best D4 detection rate on top, all panels

# (a) source metrics: F1, MCC, AUC-ROC, kappa only
A = src.loc[order, ["F1", "MCC", "AUC_ROC"]].copy()
A["Kappa"] = kps.loc[order].values
A_lab = ["F1", "MCC", "AUC", "\u03ba"]

def zoom(M, pad=0.005):
    lo = np.floor((M.values.min() - pad) * 100) / 100
    hi = min(1.0, np.ceil((M.values.max() + pad) * 100) / 100)
    return lo, hi

# ------------------------------------------------------------------ helpers
def matrix(ax, M, collabs, vmin, vmax):
    ax.imshow(M.values, cmap="Greys", vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    n_r, n_c = M.shape
    ax.set_xticks(range(n_c)); ax.set_xticklabels(collabs)
    ax.set_yticks(range(n_r)); ax.set_yticklabels([NAMES[m] for m in M.index])
    ax.set_xticks(np.arange(-.5, n_c, 1), minor=True); ax.set_yticks(np.arange(-.5, n_r, 1), minor=True)
    ax.grid(False); ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values(): s.set_visible(False)
    norm = (M.values - vmin) / (vmax - vmin)
    for i in range(n_r):
        for j in range(n_c):
            ax.text(j, i, f"{M.values[i, j]:.3f}", ha="center", va="center", fontsize=6.8,
                    color="white" if norm[i, j] > 0.5 else INK)

def panel_label(fig, ax, s, y=1.03):
    """Bold panel letter, left-aligned with the outermost extent of the axes (incl. tick/axis labels)."""
    fig.canvas.draw()
    bb = ax.get_tightbbox(fig.canvas.get_renderer())
    x_axes = ax.transAxes.inverted().transform((bb.x0, 0))[0]
    ax.text(x_axes, y, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

# ------------------------------------------------------------------ figure
W, H = 7.2, 2.75
fig = plt.figure(figsize=(W, H))
def ax_in(x, y, w, h): return fig.add_axes([x / W, y / H, w / W, h / H])
AX_Y, AX_H = 0.60, 1.95
axa = ax_in(0.98, AX_Y, 1.20, AX_H)
axb = ax_in(3.31, AX_Y, 1.20, AX_H)    # gap holds (b)'s model-name tick labels + y-label
axc = ax_in(5.95, AX_Y, 1.20, AX_H)    # gap holds (b)'s hit-count annotations + (c)'s labels

n = len(order); ys = np.arange(n)[::-1]
YLIM = (-0.6, n - 1 + 1.6)             # shared by (b) and (c): rows align, headroom for the (c) legend

# (a) source matrix
va, vb = zoom(A)
matrix(axa, A, A_lab, va, vb)
axa.set_xlabel(f"Source D1\u2013D3 metric\n(n = {N_SRC})"); axa.set_ylabel("Model")

# (b) D4 COVID detection rate h with 95 % CI (hit-rate scale)
for k, m in enumerate(order):
    y, r = ys[k], d4.loc[m]
    axb.errorbar(r.h, y, xerr=[[r.h - r.h_lo], [r.h_hi - r.h]], fmt="o", color=ACC, ms=5,
                 mec="white", mew=0.5, elinewidth=0.9, capsize=2, capthick=0.9, zorder=3)
    axb.text(r.h_hi + 0.008, y, f"{int(r.hits)}/{N_D4}", ha="left", va="center", fontsize=7,
             color=G1, clip_on=False)
axb.set_yticks(ys); axb.set_yticklabels([NAMES[m] for m in order])
axb.set_ylim(*YLIM)
axb.set_xlim(0.60, 0.90); axb.set_xticks([0.6, 0.7, 0.8, 0.9]); axb.set_xticks([0.65, 0.75, 0.85], minor=True)
axb.set_xlabel(f"COVID detection rate h\n(D4, n = {N_D4}, 95% CI)"); axb.set_ylabel("Model")
axb.tick_params(axis="y", length=0)

# (c) dumbbell source F1 -> D4 F1 (= 2h/(1+h)), 95 % CI on the D4 value
for k, m in enumerate(order):
    y, r = ys[k], d4.loc[m]
    s = src.loc[m, "F1"]
    axc.plot([r.f1, s], [y, y], color=G3, lw=1.1, zorder=1, solid_capstyle="butt")
    axc.plot(s, y, "o", color=G2, ms=5, mec="white", mew=0.5, zorder=3)
    axc.errorbar(r.f1, y, xerr=[[r.f1 - r.f1_lo], [r.f1_hi - r.f1]], fmt="o", color=ACC, ms=5,
                 mec="white", mew=0.5, elinewidth=0.9, capsize=2, capthick=0.9, zorder=4)
axc.set_yticks(ys); axc.set_yticklabels([NAMES[m] for m in order])
axc.set_ylim(*YLIM)
axc.set_xlim(0.75, 1.0); axc.set_xticks([0.8, 0.9, 1.0]); axc.set_xticks([0.75, 0.85, 0.95], minor=True)
axc.set_xlabel("Weighted F1\n(D4 value is 2h/(1+h))"); axc.set_ylabel("Model")
axc.tick_params(axis="y", length=0)
handles = [Line2D([], [], marker="o", ls="", color=G2, ms=5, mec="white", mew=0.5, label="Source D1\u2013D3"),
           Line2D([], [], marker="o", ls="-", color=ACC, ms=5, mec="white", mew=0.5, lw=0.9,
                  label="Target D4 (95% CI)")]
axc.legend(handles=handles, loc="upper left", ncol=1, handlelength=1.2, handletextpad=0.5,
           borderaxespad=0.1, borderpad=0.2, labelspacing=0.3)

panel_label(fig, axa, "(a)"); panel_label(fig, axb, "(b)"); panel_label(fig, axc, "(c)")

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGDIR, f"fig_4_3_cross_domain.{ext}"), bbox_inches="tight", pad_inches=0.03)
bb = fig.get_tightbbox(fig.canvas.get_renderer())
print(f"saved fig_4_3_cross_domain.png/.pdf -> {FIGDIR}   (tight bbox {bb.width:.2f} x {bb.height:.2f} in)")
plt.close(fig)

# ------------------------------------------------------------------ numbers for the text
pd.set_option("display.width", 160)
print("\n(a) Source (D1-D3) matrix  [Greys, vmin=%.2f, vmax=%.2f]" % (va, vb))
print(A.round(4).rename(index=NAMES))
print("\n(b)/(c) D4 (n = 360, single-class COVID) -- hit rate h, hit count, CI on both scales")
tab = d4.loc[order, ["h", "hits", "h_lo", "h_hi", "f1", "f1_lo", "f1_hi"]].rename(index=NAMES)
print(tab.round(4))
bs = src["F1"].idxmax()
print(f"\nBest source model: {NAMES[bs]}  F1={src.loc[bs,'F1']:.4f}  AUC-ROC={src.loc[bs,'AUC_ROC']:.4f}  "
      f"MCC={src.loc[bs,'MCC']:.4f}  kappa={kps[bs]:.4f}")
bt = d4["h"].idxmax()
print(f"Best D4 model    : {NAMES[bt]}  h={d4.loc[bt,'h']:.4f} ({int(d4.loc[bt,'hits'])}/{N_D4})  "
      f"h 95% CI=[{d4.loc[bt,'h_lo']:.3f}, {d4.loc[bt,'h_hi']:.3f}]  "
      f"F1=2h/(1+h)={d4.loc[bt,'f1']:.4f}  F1 95% CI=[{d4.loc[bt,'f1_lo']:.3f}, {d4.loc[bt,'f1_hi']:.3f}]")
print("\nSource F1 -> D4 F1 (drop):")
for m in order:
    print(f"  {NAMES[m]:16s} {src.loc[m,'F1']:.4f} -> {d4.loc[m,'f1']:.4f}  drop={src.loc[m,'F1']-d4.loc[m,'f1']:.4f}")
print("\nPairwise 95% CI overlap on D4 (F1 scale; identical on the h scale since h = F1/(2-F1) is monotone):")
ms = list(order); no_ov = []
for i in range(len(ms)):
    for j in range(i + 1, len(ms)):
        a, b = d4.loc[ms[i]], d4.loc[ms[j]]
        ov_f = not (a.f1_hi < b.f1_lo or b.f1_hi < a.f1_lo)
        ov_h = not (a.h_hi < b.h_lo or b.h_hi < a.h_lo)
        assert ov_f == ov_h
        print(f"  {NAMES[ms[i]]:16s} vs {NAMES[ms[j]]:16s}: {'overlap' if ov_f else 'NO overlap'}")
        if not ov_f: no_ov.append((NAMES[ms[i]], NAMES[ms[j]]))
print("Non-overlapping pairs:", "; ".join(f"{a} vs {b}" for a, b in no_ov))
