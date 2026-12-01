"""
Figure 4.7 -- pairwise DeLong tests on COVID-class AUC, raw vs Bonferroni-corrected.
  (a) raw DeLong p per model pair (lower triangle of the 5x5 matrix)
  (b) the same after Bonferroni correction over the 10 unordered model pairs
      (corrected p = min(1, 10 x raw), per-test alpha = 0.005; AUDIT_FACTS item C).
      NOTE: results/bonferroni_pvalues.csv multiplied by 20 (ordered pairs) and is superseded; it is not read.
Inputs : output v6 (utama 1)/results/delong_pvalues.csv  (5x5 symmetric matrix of raw DeLong p)
Output : ITJRD_PDARF/figures/fig_4_7_delong_bonferroni.{png,pdf}
Usage  : python fig_4_7_delong_bonferroni.py
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable

ROOT   = r"D:\UPJ\SEM 7\Tugas Akhir"
RESDIR = os.path.join(ROOT, "output v6 (utama 1)", "results")
FIGDIR = r"D:/UPJ/SEM 7/Dokumen TA/i Repo Karya Akhir Fikri/1_Naskah_Publikasi/figur-naskah"
os.makedirs(FIGDIR, exist_ok=True)

# ---- house style (copied verbatim from recomputed/make_figures.py, lines 20-32) ----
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
# -------------------------------------------------------------------------------------

NAME = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121", "efficientnet_b3": "EfficientNet-B3",
        "vgg16": "VGG-16", "vit_b_16": "ViT-B/16"}
ORDER = ["resnet50", "densenet121", "efficientnet_b3", "vgg16", "vit_b_16"]

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("  saved", name)

# ---------------------------------------------------------------- data
raw = pd.read_csv(os.path.join(RESDIR, "delong_pvalues.csv"), index_col=0).loc[ORDER, ORDER]
R = raw.values.astype(float)
assert np.allclose(R, R.T), "matrix is not symmetric"

# Bonferroni over the 10 unordered pairs (5 choose 2), computed here from the raw p.
M_PAIRS = 10
C = np.minimum(1.0, R * M_PAIRS)
np.fill_diagonal(C, 1.0)
m_enc = M_PAIRS
ALPHA, ALPHA_ADJ = 0.05, 0.05 / M_PAIRS
print(f"Bonferroni over {M_PAIRS} unordered pairs -> alpha_adj = {ALPHA_ADJ:.4f}")

# AUDIT_FACTS section C: rn50-vit 0.00349 -> 0.035 (sig), rn50-vgg16 0.0417 -> 0.417, dn121-vit 0.0267 -> 0.267
iu = np.triu_indices(5, k=1)
idx = {m: k for k, m in enumerate(ORDER)}
assert abs(C[idx["resnet50"], idx["vit_b_16"]] - 0.0349) < 5e-4
assert abs(C[idx["resnet50"], idx["vgg16"]] - 0.417) < 5e-3
assert abs(C[idx["densenet121"], idx["vit_b_16"]] - 0.267) < 5e-3
assert int((C[iu] < ALPHA).sum()) == 1, "exactly one pair must survive the 10-pair correction"

pairs = [(i, j) for i in range(5) for j in range(i)]           # lower triangle (i > j)
sig_raw = [(i, j) for i, j in pairs if R[i, j] < ALPHA]
sig_cor = [(i, j) for i, j in pairs if C[i, j] < ALPHA]        # corrected p compared with alpha (== raw p < alpha_adj)
sig_m10 = [(i, j) for i, j in pairs if min(1.0, R[i, j] * 10) < ALPHA]
fmt = lambda ij: f"{NAME[ORDER[ij[0]]]} vs {NAME[ORDER[ij[1]]]}"
print("Significant (raw, alpha=0.05):     ", [f"{fmt(p)} p={R[p]:.4f}" for p in sig_raw])
print(f"Significant (Bonferroni m={m_enc}): ", [f"{fmt(p)} p_adj={C[p]:.4f}" for p in sig_cor] or "none")
print("Would be significant with m=10:    ", [f"{fmt(p)} p_adj={min(1, R[p]*10):.4f}" for p in sig_m10] or "none")

# ---------------------------------------------------------------- colour mapping
# darkness encodes -log10(p); Greys truncated so p = 1 stays a visible light grey
VMAX = 3.0
cmap = ListedColormap(plt.cm.Greys(np.linspace(0.10, 1.0, 256)))
norm = Normalize(vmin=0.0, vmax=VMAX)
def cell_color(p):
    return cmap(norm(min(-np.log10(max(p, 1e-12)), VMAX)))
def lum(rgba):
    r, g, b = rgba[:3]; return 0.2126 * r + 0.7152 * g + 0.0722 * b

# ---------------------------------------------------------------- figure
W, H = 6.6, 2.75
S = 1.80                                     # matrix side (inches), square cells
fig = plt.figure(figsize=(W, H))
aw, ah = S / W, S / H
bottom = 0.72 / H
ax_a = fig.add_axes([0.95 / W, bottom, aw, ah])
ax_b = fig.add_axes([(0.95 + S + 1.10) / W, bottom, aw, ah])
cax  = fig.add_axes([(0.95 + S + 1.10 + S + 0.14) / W, bottom, 0.11 / W, ah])

def draw(ax, M, label_bold, label_txt, thresh):
    rows, cols = range(1, 5), range(0, 4)    # lower triangle only -> 4 x 4 staircase
    for i in rows:
        for j in cols:
            if j >= i:
                continue
            p = M[i, j]
            fc = cell_color(p)
            sig = p < thresh
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=fc, edgecolor="white", lw=1.0, zorder=1))
            if sig:
                ax.add_patch(Rectangle((j - 0.5 + 0.06, i - 0.5 + 0.06), 0.88, 0.88, facecolor="none",
                                       edgecolor=ACC, lw=1.8, zorder=3))
            tc = "white" if lum(fc) < 0.45 else INK
            ax.text(j, i, f"{p:.3f}" + ("*" if sig else ""), ha="center", va="center", fontsize=7.6,
                    color=tc, fontweight="bold" if sig else "normal", zorder=4)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(4.5, 0.5)
    ax.set_aspect("equal")
    ax.set_xticks(cols); ax.set_yticks(list(rows))
    ax.set_xticklabels([NAME[ORDER[j]] for j in cols], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticklabels([NAME[ORDER[i]] for i in rows])
    ax.tick_params(length=0, pad=3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Model"); ax.set_ylabel("Model")
    ax.text(-0.02, 1.03, label_bold, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="right")
    ax.text(0.00, 1.03, label_txt, transform=ax.transAxes, fontsize=8.5, va="bottom", ha="left")

draw(ax_a, R, "(a)", f"Raw DeLong p, α = {ALPHA:.2f}", ALPHA)
# panel (b) shows the corrected p = min(1, 10 x raw), which is compared with the family-wise alpha = 0.05
# (equivalent to raw p < ALPHA_ADJ = 0.005)
draw(ax_b, C, "(b)", f"Bonferroni-corrected (10 pairs), α = {ALPHA:.2f}", ALPHA)

sm = ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, cax=cax)
cb.set_ticks([0, 1, 2, 3]); cb.set_ticklabels(["1", "0.1", "0.01", "0.001"])
cb.ax.tick_params(length=2, width=0.7, labelsize=7.5)
cb.outline.set_linewidth(0.7)
cb.set_label("p-value", fontsize=8.5)

# small key under the colorbar
fig.text(cax.get_position().x0 - 0.005, bottom - 0.16, "* p < α", fontsize=7.5, ha="left", va="top", color=INK)

save(fig, "fig_4_7_delong_bonferroni")
