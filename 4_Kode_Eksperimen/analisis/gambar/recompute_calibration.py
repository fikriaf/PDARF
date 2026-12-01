"""
Recompute source-domain calibration (notebook v6 cells 3/15/25) on CPU.
  for each model: logits on val -> T* (NLL grid search, T in linspace(0.1,10,100))
                  logits on test -> ECE_raw / ECE_cal (15 bins), softmax(logits/T*)
Writes:
  calib/<model>_val_logits.npz   (logits, y_true)               -- cache
  calib/<model>_test_logits.npz  (logits, y_true, T_star, class_names)
  calib/calibration_recomputed.csv (model, T_star, ECE_raw, ECE_cal)
Usage: python recompute_calibration.py [model ...]
"""
import os, sys, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models, datasets, transforms

torch.set_num_threads(max(1, os.cpu_count() - 1))
torch.manual_seed(42); np.random.seed(42)

ROOT      = r"D:\UPJ\SEM 7\Tugas Akhir"
V6        = os.path.join(ROOT, "output v6 (utama 1)")
MODELS_DIR= os.path.join(V6, "models")
SPLIT_DIR = os.path.join(V6, "split_dataset")
OFFICIAL  = os.path.join(V6, "results", "calibration_ece.csv")
OUT_DIR   = os.path.join(ROOT, "output_v7_extension (utama 2)", "recomputed", "calib")
os.makedirs(OUT_DIR, exist_ok=True)

NUM_CLASSES = 3
BATCH_SIZE  = 32
MODEL_LIST  = ["resnet50", "densenet121", "efficientnet_b3", "vgg16", "vit_b_16"]
DEVICE      = torch.device("cpu")

# ── cell 3: val transform ─────────────────────────────────────────────────────
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ── cell 15: get_model (weights=None: the fine-tuned state_dict overrides all) ─
def get_model(model_name, num_classes=NUM_CLASSES):
    if model_name == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, num_classes))
    elif model_name == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier.in_features, num_classes))
    elif model_name == "efficientnet_b3":
        m = models.efficientnet_b3(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif model_name == "vgg16":
        m = models.vgg16(weights=None)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
    elif model_name == "vit_b_16":
        m = models.vit_b_16(weights=None)
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    return m

# ── cell 25: ECE (15 bins) and temperature search ─────────────────────────────
def compute_ece(y_true, y_prob, n_bins=15):
    confidences = y_prob.max(axis=1)
    predictions = y_prob.argmax(axis=1)
    correct     = (predictions == y_true).astype(float)
    bin_bounds  = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for low, high in zip(bin_bounds[:-1], bin_bounds[1:]):
        mask = (confidences > low) & (confidences <= high)
        if mask.sum() == 0:
            continue
        ece += np.abs(confidences[mask].mean() - correct[mask].mean()) * mask.sum() / len(y_true)
    return ece

def fit_temperature(logits, labels, temps=np.linspace(0.1, 10.0, 100)):
    logits = torch.tensor(logits, dtype=torch.float32); labels = torch.tensor(labels, dtype=torch.long)
    best_t, best_nll = 1.0, float("inf")
    for t in temps:
        nll = F.cross_entropy(logits / t, labels).item()
        if nll < best_nll: best_nll, best_t = nll, t
    return float(best_t)

@torch.no_grad()
def run_logits(model, loader, tag):
    outs, ys = [], []
    t0 = time.time(); n = 0
    for i, (x, y) in enumerate(loader):
        outs.append(model(x.to(DEVICE)).cpu()); ys.append(y); n += len(y)
        if (i + 1) % 10 == 0 or (i + 1) == len(loader):
            print(f"    {tag}: {n}/{len(loader.dataset)}  ({time.time()-t0:.0f}s)", flush=True)
    return torch.cat(outs).numpy().astype(np.float32), torch.cat(ys).numpy().astype(np.int64)

def main():
    todo = sys.argv[1:] or MODEL_LIST
    val_ds  = datasets.ImageFolder(os.path.join(SPLIT_DIR, "val"),  transform=val_transform)
    test_ds = datasets.ImageFolder(os.path.join(SPLIT_DIR, "test"), transform=val_transform)
    print("val  class_to_idx:", val_ds.class_to_idx, len(val_ds))
    print("test class_to_idx:", test_ds.class_to_idx, len(test_ds))
    assert val_ds.class_to_idx == test_ds.class_to_idx
    class_names = np.array(val_ds.classes)
    val_loader  = DataLoader(val_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    for m_name in todo:
        print(f"\n=== {m_name} ===", flush=True)
        t_model = time.time()
        vpath = os.path.join(OUT_DIR, f"{m_name}_val_logits.npz")
        tpath = os.path.join(OUT_DIR, f"{m_name}_test_logits.npz")
        need_val, need_test = not os.path.exists(vpath), not os.path.exists(tpath)
        if need_val or need_test:
            model = get_model(m_name)
            sd = torch.load(os.path.join(MODELS_DIR, f"{m_name}_best.pth"), map_location="cpu", weights_only=True)
            model.load_state_dict(sd); model.to(DEVICE).eval()
        if need_val:
            vl, vy = run_logits(model, val_loader, "val")
            np.savez(vpath, logits=vl, y_true=vy, class_names=class_names)
        else:
            d = np.load(vpath); vl, vy = d["logits"], d["y_true"]
        t_star = fit_temperature(vl, vy)
        if need_test:
            tl, ty = run_logits(model, test_loader, "test")
        else:
            d = np.load(tpath); tl, ty = d["logits"], d["y_true"]
        np.savez(tpath, logits=tl, y_true=ty, T_star=np.float32(t_star), class_names=class_names)

        p_raw = torch.softmax(torch.tensor(tl), 1).numpy()
        p_cal = torch.softmax(torch.tensor(tl) / t_star, 1).numpy()
        ece_raw, ece_cal = compute_ece(ty, p_raw), compute_ece(ty, p_cal)
        acc = (p_raw.argmax(1) == ty).mean()
        print(f"  {m_name}: acc={acc:.4f} ECE_raw={ece_raw:.4f} T*={t_star:.2f} ECE_cal={ece_cal:.4f}  [{time.time()-t_model:.0f}s]", flush=True)
        # append/update csv incrementally so partial runs are usable
        csv = os.path.join(OUT_DIR, "calibration_recomputed.csv")
        df = pd.read_csv(csv) if os.path.exists(csv) else pd.DataFrame(columns=["model","T_star","ECE_raw","ECE_cal","test_acc"])
        df = df[df["model"] != m_name]
        df = pd.concat([df, pd.DataFrame([{"model": m_name, "T_star": t_star, "ECE_raw": ece_raw, "ECE_cal": ece_cal, "test_acc": acc}])], ignore_index=True)
        df["order"] = df["model"].map({m: i for i, m in enumerate(MODEL_LIST)})
        df = df.sort_values("order").drop(columns="order")
        df.to_csv(csv, index=False)

    # side-by-side with official
    df  = pd.read_csv(os.path.join(OUT_DIR, "calibration_recomputed.csv"))
    off = pd.read_csv(OFFICIAL).rename(columns={"ECE_calibrated": "ECE_cal"})
    cmp = df.merge(off, on="model", suffixes=("_new", "_off"))
    cmp["dT"] = cmp["T_star_new"] - cmp["T_star_off"]
    cmp["dECE_raw"] = cmp["ECE_raw_new"] - cmp["ECE_raw_off"]
    cmp["dECE_cal"] = cmp["ECE_cal_new"] - cmp["ECE_cal_off"]
    cols = ["model","T_star_new","T_star_off","dT","ECE_raw_new","ECE_raw_off","dECE_raw","ECE_cal_new","ECE_cal_off","dECE_cal","test_acc"]
    print("\n[COMPARISON recomputed vs official]")
    print(cmp[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    cmp[cols].to_csv(os.path.join(OUT_DIR, "calibration_comparison.csv"), index=False)

if __name__ == "__main__":
    main()
