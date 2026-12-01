"""Figure 3.4 - KL Divergence scheme, LANDSCAPE layout.

Style block and drawing helpers are taken verbatim from diagram_KL.py, so the
visual language is unchanged. Only the layout is transposed: Domain P and
Domain Q become two rows, and each domain's three sub-panels (feature vectors,
50-bin marginal histogram, normalised distribution) sit side by side.
"""
import os, re

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagram_KL.py")
src = open(SRC, encoding="utf-8").read()

MARK = "# ---------------------------------------------------------------- layout ---"
prefix = src.split(MARK)[0]
prefix = (prefix.replace("W = 100.0", "W = 170.0")
                .replace("H = 78.0", "H = 80.0")
                .replace("FIG_W = 6.3", "FIG_W = 7.1")
                .replace('"#1B5566"', '"#2A2A2A"')
                .replace('"#E4ECEE"', '"#E2E2E2"'))
exec(prefix, globals())          # style, canvas, and all helpers


def domain_row(x, y, w, h, name, seed):
    """Domain panel with its three sub-panels laid out horizontally."""
    header_box(x, y, w, h, f"Domain {name}", hh=2.9, body_fc=ZONE, z=2)
    m = 1.0
    inner_top = y + h - 2.9 - m
    inner_bot = y + m
    ih = inner_top - inner_bot
    sw = (w - 2 * m - 2 * m) / 3.0
    xs = [x + m + i * (sw + m) for i in range(3)]

    sub_box(xs[0], inner_bot, sw, ih, "Feature vectors")
    feature_dots(xs[0] + 0.8, inner_bot + 0.6, sw - 1.6, ih - 3.2)

    sub_box(xs[1], inner_bot, sw, ih, "50-bin marginal histogram")
    hist_inset(xs[1] + 4.6, inner_bot + 3.9, sw - 5.6, ih - 7.1,
               seed, "Frequency", normalised=False)

    sub_box(xs[2], inner_bot, sw, ih, f"Normalized distribution {name}")
    hist_inset(xs[2] + 5.6, inner_bot + 3.9, sw - 6.6, ih - 7.3,
               seed, "Probability", normalised=True)
    return xs[2] + sw            # right edge of the last sub-panel


# ───────────────────────────────────────────────────────────── layout
M = 1.0
FULL_W = W - 2 * M

# 1. Input domain pair (full-width bar)
y_in_h = 7.0
y_in = H - M - y_in_h
header_box(M, y_in, FULL_W, y_in_h, "Input Domain Pair",
           body_lines=[(r"$D_i \;\leftrightarrow\; D_j$",
                        dict(fontsize=10.5, fontweight="bold"))], hh=2.9)

# 2. Deep feature source (full-width bar)
y_df_h = 6.4
y_df = y_in - M - y_df_h
header_box(M, y_df, FULL_W, y_df_h, "Deep Feature Source",
           body_lines=[("ResNet-50 deep features (2048-D)", dict(fontsize=8))], hh=2.9)

# 4./5. Output + footnote reserved at the bottom
fn_h, y_fn = 3.6, M
out_h = 8.6
y_out = y_fn + fn_h + 1.4

# 3. Middle band: two domain rows on the left, KL box on the right
y_mid = y_out + out_h + M
mid_h = y_df - M - y_mid
row_h = (mid_h - M) / 2.0
zone_w = 128.0
kl_x = M + zone_w + 3.0
kl_w = W - M - kl_x

right_P = domain_row(M, y_mid + row_h + M, zone_w, row_h, "P", seed=7)
right_Q = domain_row(M, y_mid, zone_w, row_h, "Q", seed=11)

kl_y = y_mid + 3.0
kl_h = mid_h - 6.0
header_box(kl_x, kl_y, kl_w, kl_h, "KL Divergence", hh=2.9, body_fc=BODY_W, z=2)
kl_cx = kl_x + kl_w / 2
ax.text(kl_cx, kl_y + kl_h * 0.60, r"$\mathbf{P \;\|\; Q}$",
        ha="center", va="center", fontsize=22, color="#1A1A1A", zorder=5)
ax.text(kl_cx, kl_y + kl_h * 0.38, "Asymmetric comparison",
        ha="center", va="center", fontsize=8, color="#1A1A1A", zorder=5)
ax.text(kl_cx, kl_y + kl_h * 0.28, "Directional marginal shift",
        ha="center", va="center", fontsize=8, color="#1A1A1A", zorder=5)

# connectors: each domain row -> KL box
arrow(M + zone_w, y_mid + row_h + M + row_h / 2, kl_x, kl_y + kl_h * 0.72)
arrow(M + zone_w, y_mid + row_h / 2, kl_x, kl_y + kl_h * 0.28)

# 4. Output (accent)
header_box(M, y_out, FULL_W, out_h, "Output", hh=2.9, head_fc=ACCENT, body_fc=BODY_W,
           body_lines=[("Marginal-distribution asymmetry score",
                        dict(fontsize=8, fontweight="bold", color=ACCENT)),
                       ("Sensitive to directional marginal shift", dict(fontsize=8))])
box(M, y_out, FULL_W, out_h, fc="none", ec=ACCENT, lw=1.0, z=4)

# 5. Footnote
fn_text = ("Implementation: 50-bin histogram, probability normalisation, "
           r"$\varepsilon$-smoothing")
fn_w = 62.0
box((W - fn_w) / 2, y_fn, fn_w, fn_h, fc=BODY_G, ec=EDGE, ls=(0, (3, 2)), style="square", z=2)
ax.text(W / 2, y_fn + fn_h / 2, fn_text, ha="center", va="center",
        fontsize=7.2, color="#1A1A1A", zorder=3)

fig.savefig(OUT_PNG, dpi=400, facecolor="white")
fig.savefig(OUT_PDF, facecolor="white")
print("saved", OUT_PNG, "| aspect %.2f" % (W / H))
