"""
Direction of miscalibration on the source-domain test split.
For each model: per-bin (10 bins, same rule as cell 26) count, mean confidence, accuracy,
for RAW and CALIBRATED (softmax(logits/T*)) probabilities, plus a verdict for the bins that
hold most of the samples: accuracy > confidence  -> under-confident
                           accuracy < confidence  -> over-confident
Usage: python calib_direction.py [model ...]
"""
import os, sys
import numpy as np, pandas as pd

ROOT  = r"D:\UPJ\SEM 7\Tugas Akhir"
CALIB = os.path.join(ROOT, "output_v7_extension (utama 2)", "recomputed", "calib")
MODELS = ["resnet50", "densenet121", "efficientnet_b3", "vgg16", "vit_b_16"]

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def bins(y, p, n_bins=10):
    conf = p.max(1); corr = (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0: continue
        rows.append({"bin": f"({lo:.1f},{hi:.1f}]", "n": int(m.sum()), "frac": m.sum() / len(y),
                     "conf": conf[m].mean(), "acc": corr[m].mean(), "acc-conf": corr[m].mean() - conf[m].mean()})
    return pd.DataFrame(rows)

def main():
    df = pd.read_csv(os.path.join(CALIB, "calibration_recomputed.csv")).set_index("model")
    todo = sys.argv[1:] or [m for m in MODELS if os.path.exists(os.path.join(CALIB, f"{m}_test_logits.npz"))]
    for m in todo:
        d = np.load(os.path.join(CALIB, f"{m}_test_logits.npz"))
        logits, y = d["logits"].astype(np.float64), d["y_true"]
        T = float(df.loc[m, "T_star"])
        p_raw, p_cal = softmax(logits), softmax(logits / T)
        br, bc = bins(y, p_raw), bins(y, p_cal)
        # bins holding most samples: take the largest bins until >= 80% of the test set is covered
        br_s = br.sort_values("n", ascending=False)
        cum, top = 0.0, []
        for _, r in br_s.iterrows():
            top.append(r); cum += r["frac"]
            if cum >= 0.80: break
        top = pd.DataFrame(top)
        w = np.average(top["acc-conf"], weights=top["n"])
        verdict = "UNDER-confident (acc > conf)" if w > 0 else "OVER-confident (acc < conf)"
        mean_conf_raw = p_raw.max(1).mean(); mean_conf_cal = p_cal.max(1).mean(); acc = (p_raw.argmax(1) == y).mean()
        print(f"\n=== {m}: T*={T:.2f}  ECE_raw={df.loc[m,'ECE_raw']:.4f}  ECE_cal={df.loc[m,'ECE_cal']:.4f}  "
              f"test acc={acc:.4f}  mean max-prob raw={mean_conf_raw:.4f} cal={mean_conf_cal:.4f}")
        print("  RAW bins:");        print(br.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print("  CALIBRATED bins:"); print(bc.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"  Bins covering {cum*100:.0f}% of samples: {list(top['bin'])}; "
              f"n-weighted (acc - conf) = {w:+.4f} -> {verdict}")

if __name__ == "__main__":
    main()
