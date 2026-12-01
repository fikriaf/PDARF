"""
Publication figures for manuscript Section 3 (Figures 8-11).
  fig8  : three-condition ablation      (numbers = notebook v7 cell 14/32 final stdout)
  fig9  : severity sub-clustering        (D3_per_image.csv, stats.json)
  fig10 : texture progression            (D3_per_image.csv, stats.json)
  fig11 : distributional boundary        (D3_per_image.csv, D1_pca.csv, stats.json)
Usage: python make_figures.py [fig8|fig9|fig10|fig11|all]
Writes PNG (400 dpi) + PDF (vector) to ITJRD_PDARF/figures/ under the existing fig_5_* names.
"""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE   = os.path.dirname(os.path.abspath(__file__))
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
SEV_COL = {"Residual": ACC, "Transitional": G2, "Acute": G1}
SEV_ORD = ["Residual", "Transitional", "Acute"]

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig); print("  saved", name)

def panel_label(ax, s, y=1.04):
    ax.text(-0.14, y, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

def ci95(x):
    x = np.asarray(x); return 1.96 * x.std(ddof=1) / np.sqrt(len(x))

def pfmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

def bracket(ax, x1, x2, y, text, h=0.004):
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=0.7, color=INK, clip_on=False)
    ax.text((x1+x2)/2, y+h*1.3, text, ha="center", va="bottom", fontsize=7.2)

# ═════════════════════════════════════════════════════════════ FIG 8
def fig8():
    scen = ["A\nRandom", "B\nStratified\nrandom", "C\nK-Means\n(proposed)"]
    src  = np.array([0.8892, 0.9076, 0.9555])
    lo   = np.array([0.8733, 0.8928, 0.9438]); hi = np.array([0.9054, 0.9224, 0.9659])
    d4   = np.array([0.8554, 0.8447, 0.8554])
    drop = np.array([0.0338, 0.0629, 0.1001])
    cols = [G2, G2, ACC]
    x = np.arange(3); w = 0.34

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.38))
    a.bar(x - w/2, src, w, color=cols, yerr=[src-lo, hi-src], error_kw=dict(lw=0.8, capsize=2.5, ecolor=INK), zorder=3)
    a.bar(x + w/2, d4, w, facecolor="white", edgecolor=cols, linewidth=1.1, zorder=3)
    for i in range(3):
        a.text(x[i]-w/2, hi[i]+0.004, f"{src[i]:.3f}", ha="center", va="bottom", fontsize=7.2)
        a.text(x[i]+w/2, d4[i]+0.004, f"{d4[i]:.3f}", ha="center", va="bottom", fontsize=7.2, color=G1)
    a.set_ylim(0.80, 1.0); a.set_yticks(np.arange(0.80, 1.001, 0.05))
    a.set_xticks(x); a.set_xticklabels(scen); a.set_ylabel("Weighted F1-score")
    a.legend(handles=[Patch(facecolor=G1, label="Source D1–D3 (bootstrap 95% CI)"),
                      Patch(facecolor="white", edgecolor=G1, label="Target D4 (MIDRC)")],
             loc="upper left", bbox_to_anchor=(0, 1.02), handlelength=1.4)
    panel_label(a, "(a)")

    b.bar(x, drop, 0.5, color=cols, zorder=3)
    for i in range(3): b.text(x[i], drop[i]+0.002, f"{drop[i]:.3f}", ha="center", va="bottom", fontsize=7.2)
    b.set_ylim(0, 0.12); b.set_xticks(x); b.set_xticklabels(scen)
    b.set_ylabel("Domain drop  (Source F1 − D4 F1)")
    panel_label(b, "(b)")
    save(fig, "fig_5_A1_threeway_ablation")

# ═════════════════════════════════════════════════════════════ FIG 9
def fig9(df, S):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1.3, 1]))
    bins = np.linspace(df.entropy.min(), df.entropy.max(), 26)
    for lbl in SEV_ORD:
        v = df[df.severity == lbl].entropy
        a.hist(v, bins=bins, histtype="stepfilled", alpha=0.85 if lbl == "Residual" else 0.55,
               color=SEV_COL[lbl], edgecolor=SEV_COL[lbl], lw=0.8, label=f"{lbl} (n={len(v)})", zorder=3 if lbl=="Residual" else 2)
    a.set_xlabel("Shannon entropy"); a.set_ylabel("Number of images")
    a.legend(loc="upper left", handlelength=1.2); panel_label(a, "(a)")

    rng = np.random.default_rng(0)
    for i, lbl in enumerate(SEV_ORD):
        v = df[df.severity == lbl].confidence.values
        b.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=6, color=SEV_COL[lbl], alpha=0.35, lw=0, zorder=2)
        m, e = v.mean(), ci95(v)
        b.errorbar(i, m, yerr=e, fmt="o", ms=4.5, color=INK, mfc="white", mew=1.1, capsize=3, lw=1.1, zorder=4)
    ymin = df.confidence.min()
    b.set_ylim(max(0.4, ymin-0.04), 1.075); b.set_xlim(-0.6, 2.6)
    b.set_xticks(range(3)); b.set_xticklabels(SEV_ORD, fontsize=7.5); b.set_ylabel("Model confidence (max softmax)")
    ph = {r["pair"]: r for r in S["posthoc"]}
    b.text(0.02, 0.05, f"Kruskal–Wallis H = {S['kruskal_H']:.1f}, {pfmt(S['kruskal_p'])}",
           transform=b.transAxes, fontsize=6.8, color=G1, va="bottom")
    bracket(b, 0, 1, 1.012, pfmt(ph["Transitional vs Residual"]["p"]), h=0.007)
    bracket(b, 0, 2, 1.044, pfmt(ph["Acute vs Residual"]["p"]), h=0.007)
    b.spines["left"].set_bounds(b.get_ylim()[0], 1.0)
    panel_label(b, "(b)")

    for lbl in SEV_ORD:
        s = df[df.severity == lbl]
        c.scatter(s.entropy, s.homogeneity, s=7, color=SEV_COL[lbl], alpha=0.6, lw=0, label=lbl)
    c.set_xlabel("Shannon entropy"); c.set_ylabel("GLCM homogeneity proxy")
    c.ticklabel_format(axis="y", useOffset=False, style="plain")
    c.legend(loc="lower left", handlelength=1.0, markerscale=1.6); panel_label(c, "(c)")
    save(fig, "fig_5_B1_severity_subclustering")

# ═════════════════════════════════════════════════════════════ FIG 10
def fig10(df, S):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw=dict(wspace=0.35))
    x, y = df.entropy.values, df.confidence.values
    for lbl in SEV_ORD:
        s = df[df.severity == lbl]
        a.scatter(s.entropy, s.confidence, s=8, color=SEV_COL[lbl], alpha=0.55, lw=0, label=lbl)
    z = np.polyfit(x, y, 1); xs = np.linspace(x.min(), x.max(), 50)
    a.plot(xs, np.poly1d(z)(xs), color=INK, lw=1.0, ls="--")
    sp = S["spearman_all"]
    a.text(0.03, 0.05, f"Spearman ρ = {sp['rho']:.3f}, {pfmt(sp['p'])}  (n = {sp['n']})",
           transform=a.transAxes, fontsize=7, color=G1, va="bottom")
    a.set_xlabel("Shannon entropy   (← residual-like        acute-like →)")
    a.set_ylabel("Model confidence"); a.set_ylim(max(0.4, y.min()-0.04), 1.02)
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.0, markerscale=1.6, columnspacing=1.4)
    panel_label(a, "(a)", y=1.13)

    q = pd.qcut(df.entropy, 5, labels=False)
    g = df.groupby(q)
    xc = g.entropy.mean().values; m = g.confidence.mean().values
    e = g.confidence.apply(ci95).values; n = g.size().values
    b.axhline(y.mean(), color=G3, lw=0.9, ls=":", zorder=1)
    b.errorbar(xc, m, yerr=e, fmt="o-", color=ACC, mfc="white", mew=1.2, ms=5, lw=1.1, capsize=3, zorder=3)
    lo, hi = (m-e).min(), (m+e).max(); pad = (hi-lo)*0.6
    b.set_ylim(lo-pad, min(1.0, hi+pad+0.01))
    b.set_xlabel("Shannon entropy (quintile mean)"); b.set_ylabel("Mean confidence ± 95% CI")
    b.text(0.98, 0.04, f"overall mean = {y.mean():.3f}   ·   n = {int(n[0])} per quintile", transform=b.transAxes, ha="right", fontsize=6.8, color=G1)
    panel_label(b, "(b)", y=1.13)
    save(fig, "fig_5_B2_texture_progression")

# ═════════════════════════════════════════════════════════════ FIG 11
def fig11(df, d1, S):
    B = S["boundary"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.55), gridspec_kw=dict(wspace=0.42))
    core, bnd = df[df.zone == "Core"], df[df.zone == "Boundary"]
    a.scatter(d1.pca1, d1.pca2, s=5, color=G3, alpha=0.7, lw=0, label=f"D1 Normal (n={len(d1)})")
    a.scatter(core.pca1, core.pca2, s=5, color=G1, alpha=0.45, lw=0, label=f"D3 core COVID (n={len(core)})")
    a.scatter(bnd.pca1, bnd.pca2, s=12, color=ACC, alpha=0.9, lw=0.3, edgecolor="white", label=f"D3 boundary zone (n={len(bnd)})")
    a.set_xlabel("PC 1"); a.set_ylabel("PC 2")
    a.legend(loc="lower right", handlelength=0.8, markerscale=1.5, fontsize=6.4); panel_label(a, "(a)")

    b.hist(df.mahalanobis, bins=32, color=G2, edgecolor="white", lw=0.4)
    b.axvline(B["threshold"], color=ACC, lw=1.1, ls="--")
    b.text(B["threshold"]+3.2, b.get_ylim()[1]*0.93, f"Q25 threshold\n= {B['threshold']:.2f}", fontsize=6.8, color=ACC, va="top")
    b.set_xlabel("Mahalanobis distance to D1 centroid"); b.set_ylabel("Number of D3 images"); panel_label(b, "(b)")

    rng = np.random.default_rng(1)
    for i, (lbl, v, col) in enumerate([("Boundary zone", bnd.confidence.values, ACC), ("Core COVID", core.confidence.values, G1)]):
        c.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=6, color=col, alpha=0.35, lw=0, zorder=2)
        m, e = v.mean(), ci95(v)
        c.errorbar(i, m, yerr=e, fmt="o", ms=4.5, color=INK, mfc="white", mew=1.1, capsize=3, lw=1.1, zorder=4)
    c.set_xlim(-0.55, 1.75); c.set_ylim(max(0.4, df.confidence.min()-0.04), 1.03)
    c.set_xticks([0, 1]); c.set_xticklabels([f"Boundary\n(n={B['boundary_n']})", f"Core\n(n={B['core_n']})"])
    c.set_ylabel("Model confidence")
    c.text(0.03, 0.05, f"Mann–Whitney (one-sided) {pfmt(B['mw_p_one_sided'])}\nCohen's d = {B['cohens_d']:.2f}",
           transform=c.transAxes, fontsize=6.8, color=G1, va="bottom")
    panel_label(c, "(c)")
    save(fig, "fig_5_B3_boundary_analysis")

# ═════════════════════════════════════════════════════════════
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("fig8", "all"): fig8()
    if which != "fig8":
        df = pd.read_csv(os.path.join(HERE, "D3_per_image.csv"))
        d1 = pd.read_csv(os.path.join(HERE, "D1_pca.csv"))
        S  = json.load(open(os.path.join(HERE, "stats.json")))
        if which in ("fig9", "all"):  fig9(df, S)
        if which in ("fig10", "all"): fig10(df, S)
        if which in ("fig11", "all"): fig11(df, d1, S)
