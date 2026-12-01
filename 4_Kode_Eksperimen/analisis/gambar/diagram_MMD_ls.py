"""Figure 3.5 - MMD scheme, LANDSCAPE layout.

Runs diagram_MMD.py with its geometry constants rewritten: the canvas is widened
(0..140 instead of 0..100), the two ResNet blocks in the Deep Feature Extraction
column are placed side by side instead of stacked, and the vertical bands are
tightened. No drawing code, style, or content is otherwise changed.
"""
import os, re

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagram_MMD.py")
src = open(SRC, encoding="utf-8").read()

SUBS = [
    ('"#1B5566"', '"#2A2A2A"'),
    # ---- canvas: 0..140 wide, shorter
    ("W_IN = 6.3", "W_IN = 7.1"),
    ("H = 83.7", "H = 80.0"),
    ("FIG_H = W_IN * H / 100.0", "FIG_H = W_IN * H / 140.0"),
    ("PT_PER_UNIT = W_IN * 72.0 / 100.0", "PT_PER_UNIT = W_IN * 72.0 / 140.0"),
    ("ax.set_xlim(0, 100)", "ax.set_xlim(0, 140)"),

    # ---- 1. input zone
    
    ("header_box(1, z_t, 98, z_h, hh", "header_box(1, z_t, 138, z_h, hh"),
    ("pb = (3.0, 4.8, 45.0, 7.8)", "pb = (4.0, 4.8, 62.0, 7.8)"),
    ("qb = (52.0, 4.8, 45.0, 7.8)", "qb = (74.0, 4.8, 62.0, 7.8)"),
    ("bus_t = 16.3", "bus_t = 16.0"),
    ("row_t = 19.5", "row_t = 19.0"),
    ("dfe_x, dfe_w = 1.0, 23.0", "dfe_x, dfe_w = 1.0, 47.0"),
    ("arrow((50.0, bus_t), (50.0, row_t))", "arrow((70.0, bus_t), (70.0, row_t))"),

    # ---- 2. processing row: shorter, wider columns
    
    ('("Dimensionality\\nReduction", dfe_x + dfe_w + gap, 21.5)',
     '("Dimensionality\\nReduction", dfe_x + dfe_w + gap, 25.0)'),
    ('("Feature Space\\nRepresentation", dfe_x + dfe_w + gap + 21.5 + gap, 21.5)',
     '("Feature Space\\nRepresentation", dfe_x + dfe_w + gap + 25.0 + gap, 27.0)'),
    ('("Kernel\\nComparison", dfe_x + dfe_w + gap + 21.5 + gap + 21.5 + gap, 23.0)',
     '("Kernel\\nComparison", dfe_x + dfe_w + gap + 25.0 + gap + 27.0 + gap, 29.0)'),

    # ---- 2a. ResNet blocks side by side
    ("def resnet_block(dom, t_top):", "def resnet_block(dom, t_top, xoff=0.0):"),
    ("dx, dw = x0 + 0.8, 5.6", "dx, dw = x0 + xoff + 0.8, 5.6"),
    ("tx0, tx1 = x0 + 8.6, x0 + 14.6", "tx0, tx1 = x0 + xoff + 8.6, x0 + xoff + 14.6"),
    ("fx, fw = x0 + 16.6, 5.0", "fx, fw = x0 + xoff + 16.6, 5.0"),
    ('resnet_block("P", t0 + 6.0)', 'resnet_block("P", t0 + 13.0, 0.0)'),
    ('resnet_block("Q", t0 + 20.0)', 'resnet_block("Q", t0 + 13.0, 23.5)'),

    # ---- 3./4. lower bands
    ("mmd_x, mmd_t, mmd_w, mmd_h = 30.0, 61.7, 40.0, 7.6",
     "mmd_x, mmd_t, mmd_w, mmd_h = 45.0, 61.0, 50.0, 7.6"),
    ("out_t, out_h = 72.5, 9.0", "out_t, out_h = 71.0, 8.0"),
    ("arrow((50, mmd_t + mmd_h), (50, out_t))", "arrow((70, mmd_t + mmd_h), (70, out_t))"),
    ("header_box(1, out_t, 98, out_h", "header_box(1, out_t, 138, out_h"),
    ("rect(1, out_t, 98, out_h", "rect(1, out_t, 138, out_h"),
    ('text(50, ob[1] + ob[3] / 2, "MMD score', 'text(70, ob[1] + ob[3] / 2, "MMD score'),
]

for old, new in SUBS:
    if src.count(old) != 1:
        raise SystemExit(f"substitution not unique ({src.count(old)}): {old[:70]!r}")
    src = src.replace(old, new)

exec(compile(src, "diagram_MMD_landscape", "exec"), {"__name__": "__main__"})
print("aspect 140/80 = %.2f" % (140 / 80))
