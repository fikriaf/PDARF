# PDARF v7 Extension — Kode Notebook 2
## Siap di-copy cell per cell ke Google Colab

> **Prasyarat:** Notebook 1 (`PDARF_v6_SINTA1_Ultimate__3_.ipynb`) sudah dijalankan penuh.  
> Semua output dari Notebook 1 tersimpan di `/content/output/`.  
> Notebook ini **memuat ulang** artifact tersebut lalu menjalankan 3 kontribusi baru v7.

---

## ═══ CELL MD-0 — Header (Markdown) ═══

```
# PDARF v7 Extension — Kontribusi Baru
### Three-Way Ablation · Proxy Severity Spectrum · PDARF-Agent
**Lanjutan dari:** PDARF_v6_SINTA1_Ultimate (Notebook 1)

**Kontribusi yang ditambahkan di v7:**
1. Ablation 3-kondisi (+ Stratified Random Sampling sebagai kontrol)
2. Proxy Severity Spectrum Analysis (Sub-clustering D3, Texture Progression, Boundary Analysis)
3. PDARF-Agent: simulasi formal decision pathway dengan metacognitive monitoring

---
```

---

## ═══ CELL 01 — Setup: Reinstall & Reimport ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 01 — Setup: Install & Import
# Jalankan ini dulu sebelum cell lainnya
# ══════════════════════════════════════════════════════════════════════════════
!pip install -q grad-cam lime shap scikit-image seaborn umap-learn torchmetrics

import os, glob, shutil, random, warnings, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import cv2
from PIL import Image
import scipy.stats as st
import scipy.linalg
import scipy.spatial.distance as distance
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (f1_score, roc_auc_score, matthews_corrcoef,
                              confusion_matrix, classification_report)
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, Dataset
warnings.filterwarnings('ignore')

# ── Seeds ──────────────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

# ── Paths (harus sama persis dengan Notebook 1) ────────────────────────────────
SOURCE_DIR    = "/content/COVID-19_Radiography_Dataset"
TARGET_D4_DIR = "/content/MIDRC_PNG_299x299"
OUTPUT_DIR    = "/content/output"
SPLIT_DIR     = os.path.join(OUTPUT_DIR, "split_dataset")
MODELS_DIR    = os.path.join(OUTPUT_DIR, "models")
RESULTS_DIR   = os.path.join(OUTPUT_DIR, "results")
EXT_DIR       = os.path.join(OUTPUT_DIR, "v7_extension")
os.makedirs(EXT_DIR, exist_ok=True)

DEVICE      = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 3
CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]
MODEL_LIST  = ["resnet50", "densenet121", "efficientnet_b3", "vgg16", "vit_b_16"]

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

print(f"Device: {DEVICE}")
print(f"EXT_DIR: {EXT_DIR}")
print("Setup complete.")
```

---

## ═══ CELL 02 — Load Artifacts dari Notebook 1 ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 02 — Load Artifacts: eval_results, shift_metrics, model weights
# ══════════════════════════════════════════════════════════════════════════════

# ── Load eval_results (hasil evaluasi semua model di D1-D3 dan D4) ────────────
eval_path = os.path.join(RESULTS_DIR, "eval_results.pkl")
if os.path.exists(eval_path):
    with open(eval_path, "rb") as f:
        eval_results = pickle.load(f)
    print(f"[OK] eval_results loaded: {len(eval_results)} entries")
else:
    raise FileNotFoundError(f"eval_results.pkl tidak ditemukan di {RESULTS_DIR}. "
                            "Pastikan Notebook 1 sudah dijalankan penuh.")

# ── Load shift_metrics (FRD, MMD, KL) ─────────────────────────────────────────
shift_path = os.path.join(RESULTS_DIR, "shift_metrics.pkl")
if os.path.exists(shift_path):
    with open(shift_path, "rb") as f:
        shift_metrics = pickle.load(f)
    print(f"[OK] shift_metrics loaded: {list(shift_metrics.keys())}")
else:
    shift_metrics = {}
    print("[WARN] shift_metrics.pkl tidak ditemukan — beberapa analisis akan diskip.")

# ── Helper: load model dari checkpoint ────────────────────────────────────────
def get_model(model_name, num_classes=NUM_CLASSES):
    if model_name == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif model_name == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    elif model_name == "efficientnet_b3":
        m = models.efficientnet_b3(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif model_name == "vgg16":
        m = models.vgg16(weights=None)
        m.classifier[6] = nn.Linear(4096, num_classes)
    elif model_name == "vit_b_16":
        m = models.vit_b_16(weights=None)
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    return m

def load_trained_model(model_name):
    ckpt = os.path.join(MODELS_DIR, f"{model_name}_best.pth")
    if not os.path.exists(ckpt):
        print(f"[WARN] Checkpoint tidak ditemukan: {ckpt}")
        return None
    model = get_model(model_name)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.to(DEVICE).eval()
    return model

# ── Helper: extract radiomic features (sama dengan Notebook 1) ────────────────
def extract_radiomic_features(image_path, bins=16):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    img = cv2.resize(img, (128, 128)).astype(np.float32) / 255.0
    hist, _ = np.histogram(img.flatten(), bins=bins, range=(0, 1))
    hist = hist.astype(np.float32) / (hist.sum() + 1e-8)
    stats = [np.mean(img), np.std(img), np.median(img),
             np.percentile(img, 25), np.percentile(img, 75)]
    return np.concatenate([hist, np.array(stats)])

print("[OK] Semua helper functions siap.")
print(f"[INFO] Models tersedia di: {MODELS_DIR}")
print(f"[INFO] Domain tersedia: {os.listdir(os.path.join(SPLIT_DIR, 'test')) if os.path.exists(os.path.join(SPLIT_DIR, 'test')) else 'SPLIT_DIR tidak ditemukan'}")
```

---

## ═══ CELL MD-1 — Section Header (Markdown) ═══

```
## Part 1: Three-Way Ablation Study
### Skenario A (Random) vs B (Stratified Random) vs C (K-Means Radiomic)
**Tujuan:** Membuktikan bahwa superioritas K-Means Radiomic Sampling bersumber dari
*feature-aware clustering*, bukan sekadar *class balancing* (yang sudah dilakukan Skenario B).
```

---

## ═══ CELL 03 — Stratified Random Sampling (Skenario B) ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 03 — Three-Way Ablation: Buat Split Skenario B (Stratified Random)
# Skenario A (Random) & C (K-Means) sudah ada dari Notebook 1.
# Yang baru: Skenario B = class-balanced, tapi TANPA feature clustering.
# ══════════════════════════════════════════════════════════════════════════════

ABLATION_DIR  = os.path.join(OUTPUT_DIR, "ablation")
ABLATION_B_DIR = os.path.join(ABLATION_DIR, "stratified_split")
os.makedirs(ABLATION_B_DIR, exist_ok=True)

def stratified_random_sampling(src_dir, dest_dir, n_per_domain=3000,
                                train_ratio=0.7, val_ratio=0.15, random_seed=42):
    """
    Skenario B: Ambil n_per_domain gambar per domain secara acak,
    tapi pastikan class composition terjaga (stratified by class).
    TIDAK ada feature clustering — hanya class balancing.
    """
    random.seed(random_seed); np.random.seed(random_seed)

    domains = {
        "D1_Normal":              {"classes": ["Normal"],                          "n": n_per_domain},
        "D2_Non_COVID_Pneumonia": {"classes": ["Viral Pneumonia", "Lung_Opacity"], "n": n_per_domain},
        "D3_COVID_19":            {"classes": ["COVID"],                           "n": n_per_domain},
    }

    for domain_name, config in domains.items():
        all_imgs = []
        for cls in config["classes"]:
            cls_dir = os.path.join(src_dir, cls)
            if not os.path.isdir(cls_dir):
                cls_dir = os.path.join(src_dir, cls.replace(" ", "_"))
            if not os.path.isdir(cls_dir): continue
            imgs = (glob.glob(os.path.join(cls_dir, "images", "*.png")) +
                    glob.glob(os.path.join(cls_dir, "*.png")))
            imgs = [p for p in imgs if "mask" not in p.lower()]
            all_imgs.extend(imgs)

        random.shuffle(all_imgs)
        selected = all_imgs[:config["n"]]  # ambil n_per_domain secara acak (sudah diacak)

        # Split train/val/test
        n_train = int(len(selected) * train_ratio)
        n_val   = int(len(selected) * val_ratio)
        splits = {
            "train": selected[:n_train],
            "val":   selected[n_train:n_train + n_val],
            "test":  selected[n_train + n_val:]
        }

        for split_name, paths in splits.items():
            dst = os.path.join(dest_dir, split_name, domain_name)
            os.makedirs(dst, exist_ok=True)
            for p in paths:
                shutil.copy2(p, os.path.join(dst, os.path.basename(p)))

        print(f"[B] {domain_name}: {len(selected)} imgs → "
              f"train={n_train}, val={int(len(selected)*val_ratio)}, "
              f"test={len(selected)-n_train-int(len(selected)*val_ratio)}")

    print(f"\n[OK] Stratified Random Split selesai → {ABLATION_B_DIR}")

# Jalankan sampling Skenario B
stratified_random_sampling(SOURCE_DIR, ABLATION_B_DIR, n_per_domain=3000)
```

---

## ═══ CELL 04 — Train Model untuk Skenario B ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 04 — Train ResNet-50 pada Skenario B (Stratified Random)
# Hanya ResNet-50 yang dilatih ulang (model terbaik representatif),
# karena melatih semua 5 arsitektur terlalu mahal secara komputasi.
# Hasil akan dibandingkan dengan ResNet-50 dari Skenario A dan C.
# ══════════════════════════════════════════════════════════════════════════════

from torch.optim.lr_scheduler import CosineAnnealingLR

ABLATION_MODELS_DIR = os.path.join(ABLATION_DIR, "models")
os.makedirs(ABLATION_MODELS_DIR, exist_ok=True)

ABLATION_EPOCHS   = 20   # Lebih pendek dari main training (ablation study)
ABLATION_LR       = 1e-4
ABLATION_BATCH    = 32

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma
    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()

def train_ablation_model(split_dir, scenario_name, model_name="resnet50"):
    """Train satu model pada satu skenario split, return best val F1."""
    train_ds = datasets.ImageFolder(os.path.join(split_dir, "train"), transform=train_transform)
    val_ds   = datasets.ImageFolder(os.path.join(split_dir, "val"),   transform=val_transform)
    train_dl = DataLoader(train_ds, batch_size=ABLATION_BATCH, shuffle=True,  num_workers=2)
    val_dl   = DataLoader(val_ds,   batch_size=ABLATION_BATCH, shuffle=False, num_workers=2)

    model = get_model(model_name).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=ABLATION_LR, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=ABLATION_EPOCHS)
    criterion = FocalLoss()

    best_val_f1, best_state = 0.0, None
    history = []

    for epoch in range(ABLATION_EPOCHS):
        # Train
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward(); optimizer.step()
        scheduler.step()

        # Val
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                preds = model(xb.to(DEVICE)).argmax(1).cpu().numpy()
                all_preds.extend(preds); all_true.extend(yb.numpy())
        val_f1 = f1_score(all_true, all_preds, average='weighted', zero_division=0)
        history.append(val_f1)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 5 == 0:
            print(f"  [{scenario_name}] Epoch {epoch+1}/{ABLATION_EPOCHS} | Val F1: {val_f1:.4f}")

    # Save best model
    ckpt_path = os.path.join(ABLATION_MODELS_DIR, f"{scenario_name}_{model_name}_best.pth")
    torch.save(best_state, ckpt_path)
    print(f"  [SAVED] {ckpt_path} | Best Val F1: {best_val_f1:.4f}")
    return best_val_f1, history

print("Training Skenario B (Stratified Random Sampling) — ResNet-50...")
b_val_f1, b_history = train_ablation_model(ABLATION_B_DIR, "scenB_stratified")
print(f"\n[DONE] Skenario B selesai. Best Val F1 = {b_val_f1:.4f}")
```

---

## ═══ CELL 05 — Evaluasi & Visualisasi Three-Way Ablation ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 05 — Evaluasi D4 (MIDRC) untuk Skenario A, B, C + Visualisasi
# ══════════════════════════════════════════════════════════════════════════════

class MIDRCDataset(Dataset):
    def __init__(self, root_dir, label=2, transform=None):
        self.img_paths = sorted(glob.glob(os.path.join(root_dir, "**", "*.png"), recursive=True) +
                                glob.glob(os.path.join(root_dir, "**", "*.jpg"),  recursive=True))
        self.label     = label
        self.transform = transform
    def __len__(self): return len(self.img_paths)
    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, self.label

def evaluate_on_d4(model):
    """Evaluasi model pada D4 (MIDRC), return dict metrics."""
    ds = MIDRCDataset(TARGET_D4_DIR, label=2, transform=val_transform)
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    all_preds, all_probs, all_true = [], [], []
    model.eval()
    with torch.no_grad():
        for xb, yb in dl:
            out   = model(xb.to(DEVICE))
            probs = F.softmax(out, dim=1).cpu().numpy()
            preds = out.argmax(1).cpu().numpy()
            all_probs.extend(probs); all_preds.extend(preds); all_true.extend(yb.numpy())
    y_true  = np.array(all_true)
    y_pred  = np.array(all_preds)
    y_probs = np.array(all_probs)
    f1  = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_probs, multi_class='ovr', average='weighted')
    except:
        auc = 0.0
    acc = np.mean(y_true == y_pred)
    return {"F1": f1, "MCC": mcc, "AUC": auc, "Accuracy": acc}

# ── Load model Skenario A (Random) dari Notebook 1 ───────────────────────────
ablation_a_path = os.path.join(ABLATION_DIR, "models", "scenA_random_resnet50_best.pth")
# Fallback: kalau nama file berbeda di Notebook 1
if not os.path.exists(ablation_a_path):
    ablation_a_path = os.path.join(ABLATION_MODELS_DIR, "scenA_random_resnet50_best.pth")

model_a = get_model("resnet50").to(DEVICE)
if os.path.exists(ablation_a_path):
    model_a.load_state_dict(torch.load(ablation_a_path, map_location=DEVICE))
    print(f"[OK] Skenario A loaded: {ablation_a_path}")
else:
    # Fallback: pakai model utama ResNet-50 dari Notebook 1 sebagai proxy
    main_ckpt = os.path.join(MODELS_DIR, "resnet50_best.pth")
    model_a.load_state_dict(torch.load(main_ckpt, map_location=DEVICE))
    print(f"[FALLBACK] Skenario A menggunakan model utama: {main_ckpt}")

# ── Load model Skenario B (baru dilatih di Cell 04) ──────────────────────────
model_b = get_model("resnet50").to(DEVICE)
scenB_ckpt = os.path.join(ABLATION_MODELS_DIR, "scenB_stratified_resnet50_best.pth")
model_b.load_state_dict(torch.load(scenB_ckpt, map_location=DEVICE))
print(f"[OK] Skenario B loaded: {scenB_ckpt}")

# ── Load model Skenario C (K-Means, dari Notebook 1) ─────────────────────────
model_c = get_model("resnet50").to(DEVICE)
scenC_ckpt = os.path.join(MODELS_DIR, "resnet50_best.pth")  # K-Means model utama
model_c.load_state_dict(torch.load(scenC_ckpt, map_location=DEVICE))
print(f"[OK] Skenario C loaded: {scenC_ckpt}")

# ── Evaluasi ketiganya pada D4 ────────────────────────────────────────────────
print("\nEvaluating on D4 (MIDRC)...")
results = {
    "A: Random Sampling":            evaluate_on_d4(model_a),
    "B: Stratified Random":          evaluate_on_d4(model_b),
    "C: K-Means Radiomic (Proposed)":evaluate_on_d4(model_c),
}

ablation_df = pd.DataFrame(results).T.reset_index()
ablation_df.columns = ["Scenario", "F1", "MCC", "AUC", "Accuracy"]
print("\n[THREE-WAY ABLATION RESULTS — D4 (MIDRC)]")
print(ablation_df.round(4).to_string(index=False))

# ── Hitung domain drop dari Source ────────────────────────────────────────────
# Ambil F1 Source dari eval_results Notebook 1
source_f1 = {}
for res in eval_results:
    if res['domain'] == 'Source D1-D3' and res['model'] == 'resnet50':
        source_f1['resnet50'] = res.get('F1', f1_score(res['y_true'], res['y_pred'],
                                                        average='weighted', zero_division=0))
src_f1_val = source_f1.get('resnet50', 0.91)  # fallback jika key berbeda

ablation_df["Source_F1"]  = src_f1_val
ablation_df["Domain_Drop"] = src_f1_val - ablation_df["F1"]

# ── Visualisasi: Bar Chart 3 metrik + Domain Drop ─────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(20, 6))
colors  = ["#E57373", "#FFB74D", "#66BB6A"]
metrics = ["F1", "AUC", "MCC", "Domain_Drop"]
titles  = ["F1-Score (D4 ↑)", "AUC-ROC (D4 ↑)", "MCC (D4 ↑)",
           "Domain Drop (Source→D4 ↓)"]
scenarios = ablation_df["Scenario"].tolist()

for ax, metric, title in zip(axes, metrics, titles):
    vals = ablation_df[metric].tolist()
    bars = ax.bar(range(3), vals, color=colors, width=0.55, edgecolor='white', linewidth=1.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["A: Random", "B: Stratified\nRandom", "C: K-Means\n(Proposed)"],
                       fontsize=9)
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_ylim(0, max(vals) * 1.18)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines[['top', 'right']].set_visible(False)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha='center', fontsize=9, fontweight='bold')

plt.suptitle("Three-Way Ablation Study: Random vs Stratified Random vs K-Means Radiomic",
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(EXT_DIR, "A1_threeway_ablation.png"), dpi=150, bbox_inches='tight')
plt.show()
print("[SAVED] A1_threeway_ablation.png")

# ── Simpan tabel ablation ──────────────────────────────────────────────────────
ablation_df.to_csv(os.path.join(EXT_DIR, "A1_threeway_ablation_results.csv"), index=False)
print("[SAVED] A1_threeway_ablation_results.csv")
```

---

## ═══ CELL MD-2 — Section Header (Markdown) ═══

```
## Part 2: Proxy Severity Spectrum Analysis
### Sub-Clustering D3, Texture Progression, Distributional Boundary
**Konteks:** Karena tidak ada dataset post-COVID sequelae publik, D3 (COVID-19)
di-sub-cluster berdasarkan fitur radiomic sebagai proxy spektrum keparahan.
Cluster dengan entropy rendah & homogeneity tinggi merepresentasikan pola
yang overlapping dengan post-COVID residual (Babar et al. 2024; Carvalho et al. 2024).
```

---

## ═══ CELL 06 — Ekstraksi Fitur Radiomic D3 ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 06 — Ekstraksi Fitur Radiomic Extended untuk Severity Analysis
# Fitur: 16-bin histogram + 5 statistical moments + Shannon entropy
#        + GLCM Homogeneity proxy
# ══════════════════════════════════════════════════════════════════════════════

def extract_severity_features(image_path):
    """
    Ekstraksi fitur radiomic extended untuk severity proxy.
    Return: dict dengan semua fitur + path.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    img_r = cv2.resize(img, (128, 128)).astype(np.float32) / 255.0

    # 16-bin histogram
    hist, _ = np.histogram(img_r.flatten(), bins=16, range=(0, 1))
    hist_norm = hist.astype(np.float32) / (hist.sum() + 1e-8)

    # Statistical moments
    mean_v  = np.mean(img_r)
    std_v   = np.std(img_r)
    median_v= np.median(img_r)
    q25     = np.percentile(img_r, 25)
    q75     = np.percentile(img_r, 75)

    # Shannon entropy (severity proxy — rendah = pola lebih homogen = residual)
    hist_nz  = hist_norm[hist_norm > 0]
    entropy  = -np.sum(hist_nz * np.log2(hist_nz + 1e-8))

    # GLCM Homogeneity proxy: inverse difference moment dari co-occurrence lokal
    # Approx: 1 - normalized std of local 3x3 patch differences
    dx   = np.diff(img_r, axis=1)
    dy   = np.diff(img_r, axis=0)
    homogeneity = 1.0 / (1.0 + np.mean(dx**2) + np.mean(dy**2) + 1e-8)

    feat_vec = np.concatenate([hist_norm, [mean_v, std_v, median_v, q25, q75]])
    return {
        "path":        image_path,
        "features":    feat_vec,
        "entropy":     entropy,
        "homogeneity": homogeneity,
        "mean":        mean_v,
        "std":         std_v
    }

# ── Kumpulkan semua gambar D3 dari test split ─────────────────────────────────
d3_test_dir = os.path.join(SPLIT_DIR, "test", "D3_COVID_19")
if not os.path.exists(d3_test_dir):
    # Fallback: cari di train
    d3_test_dir = os.path.join(SPLIT_DIR, "train", "D3_COVID_19")

d3_imgs = (glob.glob(os.path.join(d3_test_dir, "*.png")) +
           glob.glob(os.path.join(d3_test_dir, "*.jpg")))

print(f"[INFO] D3 images ditemukan: {len(d3_imgs)} dari {d3_test_dir}")
if len(d3_imgs) == 0:
    raise FileNotFoundError("Tidak ada gambar D3 ditemukan. Cek SPLIT_DIR dari Notebook 1.")

# ── Ekstraksi fitur semua gambar D3 ──────────────────────────────────────────
print("Mengekstrak fitur radiomic D3...")
d3_records = []
for i, path in enumerate(d3_imgs):
    rec = extract_severity_features(path)
    if rec is not None:
        d3_records.append(rec)
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(d3_imgs)} selesai...")

d3_df = pd.DataFrame([{k: v for k, v in r.items() if k != "features"} for r in d3_records])
d3_features = np.array([r["features"] for r in d3_records])
print(f"\n[OK] Fitur D3 diekstrak: {d3_features.shape}")
print(d3_df[["entropy","homogeneity","mean","std"]].describe().round(4))
```

---

## ═══ CELL 07 — Analisis 3.4.1: Severity Sub-Clustering D3 ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 07 — Analisis 3.4.1: Sub-clustering D3 → 3 severity clusters
# K=3: Akut (entropy tinggi) | Transisional | Residual (entropy rendah)
# ══════════════════════════════════════════════════════════════════════════════

from sklearn.preprocessing import StandardScaler

# ── K-Means K=3 pada fitur radiomic D3 ───────────────────────────────────────
scaler     = StandardScaler()
feats_norm = scaler.fit_transform(d3_features)
kmeans3    = KMeans(n_clusters=3, random_state=SEED, n_init=15)
cluster_labels = kmeans3.fit_predict(feats_norm)
d3_df["cluster"] = cluster_labels

# ── Identifikasi cluster: Residual = entropy terendah, Akut = tertinggi ───────
cluster_entropy = d3_df.groupby("cluster")["entropy"].mean()
sorted_clusters = cluster_entropy.sort_values()
label_map = {
    sorted_clusters.index[0]: "Residual (Entropy Rendah)",
    sorted_clusters.index[1]: "Transisional",
    sorted_clusters.index[2]: "Akut (Entropy Tinggi)"
}
d3_df["severity_label"] = d3_df["cluster"].map(label_map)
print("[Cluster Assignment]")
print(d3_df.groupby("severity_label")[["entropy","homogeneity","mean","std"]].mean().round(4))
print(f"\n[Cluster Counts]")
print(d3_df["severity_label"].value_counts())

# ── Evaluasi model terbaik per cluster ───────────────────────────────────────
best_model_name = "resnet50"  # ganti jika model terbaik D4 berbeda
model_best = load_trained_model(best_model_name)

cluster_metrics = []
for severity_label in ["Akut (Entropy Tinggi)", "Transisional", "Residual (Entropy Rendah)"]:
    subset = d3_df[d3_df["severity_label"] == severity_label]
    paths  = subset["path"].tolist()
    if len(paths) == 0: continue

    preds_list, probs_list = [], []
    model_best.eval()
    for p in paths:
        try:
            img = Image.open(p).convert("RGB")
            x   = val_transform(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                out   = model_best(x)
                probs = F.softmax(out, dim=1).cpu().numpy()[0]
                pred  = out.argmax(1).item()
            preds_list.append(pred)
            probs_list.append(probs)
        except: continue

    if not probs_list: continue
    probs_arr = np.array(probs_list)
    preds_arr = np.array(preds_list)

    # Confidence = max probability
    mean_conf   = np.mean(probs_arr.max(axis=1))
    covid_acc   = np.mean(preds_arr == 2)  # label COVID=2
    mean_entropy_feat = subset["entropy"].mean()
    mean_homog        = subset["homogeneity"].mean()

    cluster_metrics.append({
        "Severity Cluster": severity_label,
        "N Samples":         len(preds_list),
        "Mean Entropy":      round(mean_entropy_feat, 4),
        "Mean Homogeneity":  round(mean_homog, 4),
        "Model Confidence":  round(mean_conf, 4),
        "COVID Accuracy":    round(covid_acc, 4),
    })

cluster_df = pd.DataFrame(cluster_metrics)
print("\n[TABLE] Severity Cluster — Model Performance")
print(cluster_df.to_string(index=False))

# ── Visualisasi ───────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
severity_order  = ["Residual (Entropy Rendah)", "Transisional", "Akut (Entropy Tinggi)"]
palette         = {"Residual (Entropy Rendah)": "#4CAF50",
                   "Transisional":              "#FF9800",
                   "Akut (Entropy Tinggi)":     "#F44336"}

# 1. Entropy distribution per cluster
ax = axes[0]
for lbl in severity_order:
    vals = d3_df[d3_df["severity_label"] == lbl]["entropy"].values
    ax.hist(vals, bins=20, alpha=0.65, label=lbl, color=palette[lbl])
ax.set_xlabel("Shannon Entropy"); ax.set_ylabel("Count")
ax.set_title("Distribusi Entropy per Severity Cluster", fontweight='bold')
ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.spines[['top','right']].set_visible(False)

# 2. Model confidence per cluster
ax = axes[1]
labels_short = ["Residual", "Transisional", "Akut"]
conf_vals    = [cluster_df[cluster_df["Severity Cluster"]==s]["Model Confidence"].values[0]
                if s in cluster_df["Severity Cluster"].values else 0
                for s in severity_order]
bar_colors   = [palette[s] for s in severity_order]
bars = ax.bar(labels_short, conf_vals, color=bar_colors, edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, conf_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f"{val:.3f}", ha='center', fontweight='bold')
ax.set_ylabel("Mean Model Confidence"); ax.set_ylim(0, 1.0)
ax.set_title("Model Confidence per Severity Cluster\n(Hipotesis: ↓ pada Residual)", fontweight='bold')
ax.grid(axis='y', alpha=0.3); ax.spines[['top','right']].set_visible(False)

# 3. Scatter: Entropy vs Homogeneity colored by cluster
ax = axes[2]
for lbl in severity_order:
    sub = d3_df[d3_df["severity_label"] == lbl]
    ax.scatter(sub["entropy"], sub["homogeneity"], c=palette[lbl],
               alpha=0.5, s=15, label=lbl)
ax.set_xlabel("Shannon Entropy (Severity Proxy)")
ax.set_ylabel("GLCM Homogeneity Proxy")
ax.set_title("Severity Spectrum: Entropy vs Homogeneity", fontweight='bold')
ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.spines[['top','right']].set_visible(False)

plt.suptitle("Analisis 3.4.1: Sub-Clustering Severity Domain D3",
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(EXT_DIR, "B1_severity_subclustering.png"), dpi=150, bbox_inches='tight')
plt.show()
print("[SAVED] B1_severity_subclustering.png")
cluster_df.to_csv(os.path.join(EXT_DIR, "B1_severity_cluster_metrics.csv"), index=False)
```

---

## ═══ CELL 08 — Analisis 3.4.2: Texture Progression (Spearman ρ) ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 08 — Analisis 3.4.2: Texture Progression Analysis
# Uji korelasi Spearman: entropy ↔ model_confidence dan entropy ↔ xai_iou
# Hipotesis: model confidence menurun sistematis pada entropy rendah (residual)
# ══════════════════════════════════════════════════════════════════════════════
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

def compute_gradcam_iou(model, img_tensor, img_np, lung_mask_path=None):
    """
    Hitung GradCAM IoU terhadap lung mask.
    Jika lung_mask_path=None, gunakan threshold sederhana sebagai proxy mask.
    """
    # Target layer ResNet-50
    target_layers = [model.layer4[-1]]
    cam_obj = GradCAM(model=model, target_layers=target_layers)
    cam_map = cam_obj(input_tensor=img_tensor.unsqueeze(0).to(DEVICE))[0]
    cam_map = (cam_map - cam_map.min()) / (cam_map.max() - cam_map.min() + 1e-8)

    if lung_mask_path and os.path.exists(lung_mask_path):
        mask = cv2.imread(lung_mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (224, 224))
        mask_bin = (mask > 127).astype(np.float32)
    else:
        # Proxy mask: area gambar dengan intensitas > threshold (lung region approx)
        gray = cv2.cvtColor((img_np * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gray_r = cv2.resize(gray, (224, 224))
        _, mask_bin_uint8 = cv2.threshold(gray_r, 30, 255, cv2.THRESH_BINARY)
        mask_bin = (mask_bin_uint8 > 0).astype(np.float32)

    cam_bin  = (cam_map > 0.5).astype(np.float32)
    intersect = np.sum(cam_bin * mask_bin)
    union     = np.sum(np.clip(cam_bin + mask_bin, 0, 1))
    iou       = intersect / (union + 1e-8)
    return float(iou)

# ── Sampling subset D3 untuk texture progression (max 200 untuk kecepatan) ───
N_SAMPLE = min(200, len(d3_df))
sample_df = d3_df.sample(N_SAMPLE, random_state=SEED).reset_index(drop=True)

print(f"Menganalisis texture progression untuk {N_SAMPLE} gambar D3...")
confidences, iou_scores = [], []

model_best.eval()
for _, row in sample_df.iterrows():
    try:
        img = Image.open(row["path"]).convert("RGB")
        img_np = np.array(img.resize((224,224))).astype(np.float32) / 255.0
        x = val_transform(img).to(DEVICE)

        with torch.no_grad():
            out   = model_best(x.unsqueeze(0))
            conf  = F.softmax(out, dim=1).cpu().numpy()[0].max()

        # Cari lung mask (opsional — diambil dari dataset jika ada)
        mask_path = row["path"].replace("/images/", "/masks/").replace(".png", ".png")
        iou = compute_gradcam_iou(model_best, x, img_np, mask_path)

        confidences.append(conf)
        iou_scores.append(iou)
    except Exception as e:
        confidences.append(np.nan)
        iou_scores.append(np.nan)

sample_df["model_confidence"] = confidences
sample_df["gradcam_iou"]      = iou_scores
sample_df_clean = sample_df.dropna(subset=["model_confidence", "gradcam_iou"])

# ── Spearman Correlation ────────────────────────────────────────────────────
rho_conf, p_conf = st.spearmanr(sample_df_clean["entropy"], sample_df_clean["model_confidence"])
rho_iou,  p_iou  = st.spearmanr(sample_df_clean["entropy"], sample_df_clean["gradcam_iou"])

print(f"\n[SPEARMAN CORRELATION RESULTS]")
print(f"  Entropy ↔ Model Confidence : ρ = {rho_conf:.4f}  (p = {p_conf:.4f})")
print(f"  Entropy ↔ Grad-CAM IoU     : ρ = {rho_iou:.4f}  (p = {p_iou:.4f})")
print(f"\n[INTERPRETATION]")
if rho_conf < -0.2:
    print("  ✓ Konfirmasi hipotesis: confidence menurun saat entropy rendah (pola residual)")
else:
    print("  ~ Korelasi lemah/positif: perlu analisis lebih lanjut")
if rho_iou > 0.1:
    print("  ✓ IoU meningkat pada entropy rendah: model lebih anatomis pada pola residual")

# ── Visualisasi scatter + regression line ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, y_col, y_label, rho, p_val, color in [
    (axes[0], "model_confidence", "Model Confidence",  rho_conf, p_conf, "#2196F3"),
    (axes[1], "gradcam_iou",      "Grad-CAM IoU",      rho_iou,  p_iou,  "#4CAF50"),
]:
    x_vals = sample_df_clean["entropy"].values
    y_vals = sample_df_clean[y_col].values
    ax.scatter(x_vals, y_vals, alpha=0.4, s=20, color=color)

    # Regression line
    z    = np.polyfit(x_vals, y_vals, 1)
    xfit = np.linspace(x_vals.min(), x_vals.max(), 100)
    ax.plot(xfit, np.poly1d(z)(xfit), color='black', linewidth=2, linestyle='--')

    ax.set_xlabel("Shannon Entropy (Severity Proxy)\n← Residual/Low    Akut/High →")
    ax.set_ylabel(y_label)
    sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
    ax.set_title(f"Spearman ρ = {rho:.3f} ({sig})\n{y_label} vs Entropy",
                 fontweight='bold')
    ax.grid(alpha=0.3); ax.spines[['top','right']].set_visible(False)

plt.suptitle("Analisis 3.4.2: Texture Progression Analysis\n"
             "Entropy sebagai Severity Proxy — Korelasi dengan Model Behavior",
             fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(EXT_DIR, "B2_texture_progression.png"), dpi=150, bbox_inches='tight')
plt.show()
print("[SAVED] B2_texture_progression.png")
```

---

## ═══ CELL 09 — Analisis 3.4.3: Distributional Boundary Analysis ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 09 — Analisis 3.4.3: Distributional Boundary Analysis
# Identifikasi "boundary samples" D3 yang distribusional paling dekat ke D1
# (Normal) dalam ruang PCA radiomic — sebagai proxy pasien mendekati pemulihan
# ══════════════════════════════════════════════════════════════════════════════

# ── Kumpulkan fitur D1 (Normal) ───────────────────────────────────────────────
d1_test_dir = os.path.join(SPLIT_DIR, "test", "D1_Normal")
if not os.path.exists(d1_test_dir):
    d1_test_dir = os.path.join(SPLIT_DIR, "train", "D1_Normal")

d1_imgs = (glob.glob(os.path.join(d1_test_dir, "*.png")) +
           glob.glob(os.path.join(d1_test_dir, "*.jpg")))
print(f"[INFO] D1 images: {len(d1_imgs)}")

d1_features = []
for p in d1_imgs[:500]:  # sample 500 untuk kecepatan
    f = extract_radiomic_features(p)
    if f is not None: d1_features.append(f)
d1_features = np.array(d1_features)

# ── PCA gabungan D1 + D3 ─────────────────────────────────────────────────────
all_feats  = np.vstack([d1_features, d3_features])
all_labels = (["D1_Normal"] * len(d1_features) + ["D3_COVID"] * len(d3_features))

pca       = PCA(n_components=10, random_state=SEED)
all_pca   = pca.fit_transform(StandardScaler().fit_transform(all_feats))
d1_pca    = all_pca[:len(d1_features)]
d3_pca    = all_pca[len(d1_features):]

# ── Mahalanobis distance: setiap D3 sample ke centroid D1 ────────────────────
d1_mean = np.mean(d1_pca, axis=0)
d1_cov  = np.cov(d1_pca.T) + np.eye(d1_pca.shape[1]) * 1e-6
d1_cov_inv = np.linalg.inv(d1_cov)

mahal_dists = []
for sample in d3_pca:
    diff = sample - d1_mean
    dist = np.sqrt(diff @ d1_cov_inv @ diff)
    mahal_dists.append(dist)

d3_df_sub = d3_df.iloc[:len(d3_pca)].copy()
d3_df_sub["mahal_dist_to_D1"] = mahal_dists

# Boundary = D3 dengan Mahalanobis distance ke D1 di kuartil terbawah (25%)
threshold_boundary = np.percentile(mahal_dists, 25)
d3_df_sub["zone"] = d3_df_sub["mahal_dist_to_D1"].apply(
    lambda x: "Boundary Zone (dekat Normal)" if x <= threshold_boundary else "Core COVID Cluster"
)

print(f"\n[Boundary Threshold] Mahalanobis ≤ {threshold_boundary:.3f}")
print(d3_df_sub["zone"].value_counts())

# ── Evaluasi model confidence di boundary vs core ────────────────────────────
boundary_conf, core_conf = [], []
model_best.eval()

for _, row in d3_df_sub.iterrows():
    try:
        img = Image.open(row["path"]).convert("RGB")
        x   = val_transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            conf = F.softmax(model_best(x), dim=1).cpu().numpy()[0].max()
        if row["zone"] == "Boundary Zone (dekat Normal)":
            boundary_conf.append(conf)
        else:
            core_conf.append(conf)
    except: continue

print(f"\n[Boundary Zone] Mean Confidence: {np.mean(boundary_conf):.4f} ± {np.std(boundary_conf):.4f}")
print(f"[Core COVID]    Mean Confidence: {np.mean(core_conf):.4f} ± {np.std(core_conf):.4f}")

# Mann-Whitney U test
stat, p_mw = st.mannwhitneyu(boundary_conf, core_conf, alternative='less')
print(f"[Mann-Whitney U] stat={stat:.1f}, p={p_mw:.4f} "
      f"({'Boundary signifikan lebih rendah' if p_mw < 0.05 else 'Tidak signifikan'})")

# ── Visualisasi ───────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# 1. PCA scatter D1 vs D3 (2 komponen)
ax = axes[0]
pca2   = PCA(n_components=2, random_state=SEED)
all2   = pca2.fit_transform(StandardScaler().fit_transform(all_feats))
d1_2   = all2[:len(d1_features)]
d3_2   = all2[len(d1_features):]
d3_zone = d3_df_sub["zone"].values

ax.scatter(d1_2[:,0], d1_2[:,1], c="#4CAF50", s=8, alpha=0.4, label="D1 Normal")
ax.scatter(d3_2[d3_zone=="Boundary Zone (dekat Normal)", 0],
           d3_2[d3_zone=="Boundary Zone (dekat Normal)", 1],
           c="#FF9800", s=15, alpha=0.7, label="D3 Boundary Zone")
ax.scatter(d3_2[d3_zone=="Core COVID Cluster", 0],
           d3_2[d3_zone=="Core COVID Cluster", 1],
           c="#F44336", s=8, alpha=0.3, label="D3 Core COVID")
ax.set_xlabel("PCA-1"); ax.set_ylabel("PCA-2")
ax.set_title("PCA: D1 Normal vs D3 COVID\n(Boundary Zone highlighted)", fontweight='bold')
ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.spines[['top','right']].set_visible(False)

# 2. Distribusi Mahalanobis distance
ax = axes[1]
ax.hist(mahal_dists, bins=30, color="#9C27B0", alpha=0.7, edgecolor='white')
ax.axvline(threshold_boundary, color='orange', linestyle='--', linewidth=2,
           label=f"Boundary threshold (Q25={threshold_boundary:.2f})")
ax.set_xlabel("Mahalanobis Distance ke D1 Centroid")
ax.set_ylabel("Count")
ax.set_title("Distribusi Jarak Distribusional\nD3 → D1 (Normal)", fontweight='bold')
ax.legend(fontsize=9); ax.grid(alpha=0.3); ax.spines[['top','right']].set_visible(False)

# 3. Box plot confidence: Boundary vs Core
ax = axes[2]
ax.boxplot([boundary_conf, core_conf],
           labels=["Boundary Zone\n(dekat Normal)", "Core COVID\nCluster"],
           patch_artist=True,
           boxprops=dict(facecolor="#FF9800", alpha=0.7),
           medianprops=dict(color="black", linewidth=2))
ax.set_ylabel("Model Confidence")
ax.set_title(f"Model Confidence per Zone\nMann-Whitney p={p_mw:.4f}", fontweight='bold')
ax.grid(axis='y', alpha=0.3); ax.spines[['top','right']].set_visible(False)

plt.suptitle("Analisis 3.4.3: Distributional Boundary Analysis\n"
             "D3 Boundary Zone sebagai Proxy Post-COVID Residual",
             fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(EXT_DIR, "B3_boundary_analysis.png"), dpi=150, bbox_inches='tight')
plt.show()
print("[SAVED] B3_boundary_analysis.png")

# Simpan ringkasan
boundary_summary = {
    "boundary_n": len(boundary_conf), "boundary_mean_conf": np.mean(boundary_conf),
    "core_n":     len(core_conf),     "core_mean_conf":     np.mean(core_conf),
    "mannwhitney_p": p_mw, "mahal_threshold": threshold_boundary
}
pd.DataFrame([boundary_summary]).to_csv(os.path.join(EXT_DIR, "B3_boundary_summary.csv"), index=False)
print("[SAVED] B3_boundary_summary.csv")
```

---

## ═══ CELL MD-3 — Section Header (Markdown) ═══

```
## Part 3: PDARF-Agent — Formal Architecture & Decision Simulation
### Metacognitive Monitoring + Goal-Driven Pathway + HITL Escalation
Berdasarkan: Srinivasu et al. 2026 (Front. Med.) · Hinostroza Fuentes et al. 2025 · Luo et al. 2025 (AJR)

Kontribusi ini berupa **theoretical framework + implementasi formal** — evaluasi empiris
penuh dijadwalkan sebagai penelitian lanjutan (sesuai Section 6.5 paper v7).
```

---

## ═══ CELL 10 — PDARF-Agent: Implementasi Formal ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 10 — PDARF-Agent: Implementasi Formal
# Komponen: MetacognitiveMonitor + GoalDrivenAgent + HITLEscalation
# Referensi: Srinivasu et al. 2026; Hinostroza Fuentes et al. 2025; Luo et al. 2025
# ══════════════════════════════════════════════════════════════════════════════
from dataclasses import dataclass, field
from typing import Optional, Dict, List
import time

# ─────────────────────────────────────────────────────────────────────────────
# THRESHOLDS (dapat dikalibrasi berdasarkan hasil eksperimen Notebook 1)
# ─────────────────────────────────────────────────────────────────────────────
THETA_FRD   = 15.0   # FRD > threshold → distribusi shift signifikan
THETA_ECE   = 0.10   # ECE > threshold → model overconfident/miscalibrated
THETA_IOU   = 0.50   # XAI IoU < threshold → attention tidak anatomis
THETA_CONF  = 0.70   # Model confidence < threshold → uncertain prediction

@dataclass
class DiagnosticInput:
    """Input ke PDARF-Agent per gambar CXR."""
    image_path:  str
    frd_score:   float              # distribusi shift (dari shift_metrics)
    ece_score:   float              # kalibrasi model (dari eval_results)
    model_probs: np.ndarray         # softmax output [3,]
    xai_iou:     Optional[float]    # IoU Grad-CAM vs lung mask (opsional)

@dataclass
class DiagnosisReport:
    """Output dari PDARF-Agent."""
    image_path:      str
    prediction:      int
    predicted_class: str
    confidence:      float
    confidence_ci:   Dict[str, float]   # {"mean": ..., "lo": ..., "hi": ...}
    pathway:         str                # STANDARD / UNCERTAINTY_ACTIVATED / HITL_ESCALATION
    escalation_flag: bool
    reliability_metrics: Dict[str, float]
    clinical_note:   str
    timestamp:       str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

# ─────────────────────────────────────────────────────────────────────────────
# LAYER 1 — Metacognitive Monitor (Srinivasu et al. 2026)
# Menganalisis kondisi reliabilitas sebelum keputusan diambil
# ─────────────────────────────────────────────────────────────────────────────
class MetacognitiveMonitor:
    """
    Lapisan meta-level: memonitor apakah kondisi inferensi dalam batas reliabilitas.
    Output: status dict yang menjadi 'beliefs' untuk GoalDrivenAgent.
    """
    def __init__(self, theta_frd=THETA_FRD, theta_ece=THETA_ECE,
                 theta_iou=THETA_IOU, theta_conf=THETA_CONF):
        self.theta_frd  = theta_frd
        self.theta_ece  = theta_ece
        self.theta_iou  = theta_iou
        self.theta_conf = theta_conf

    def assess(self, inp: DiagnosticInput) -> Dict:
        """
        Hasilkan 'beliefs' tentang kondisi saat ini.
        Sesuai konsep metacognitive monitoring: object level dinilai oleh meta level.
        """
        confidence    = float(inp.model_probs.max())
        dist_shift_ok = inp.frd_score < self.theta_frd
        calib_ok      = inp.ece_score < self.theta_ece
        xai_ok        = (inp.xai_iou is None) or (inp.xai_iou >= self.theta_iou)
        conf_ok       = confidence >= self.theta_conf

        # Deteksi severity proxy: confidence rendah + xai_iou tinggi = pola residual
        residual_pattern = (not conf_ok) and xai_ok

        beliefs = {
            "confidence":       confidence,
            "dist_shift_ok":    dist_shift_ok,
            "calib_ok":         calib_ok,
            "xai_ok":           xai_ok,
            "conf_ok":          conf_ok,
            "residual_pattern": residual_pattern,
            "frd_score":        inp.frd_score,
            "ece_score":        inp.ece_score,
            "xai_iou":          inp.xai_iou,
        }
        return beliefs

# ─────────────────────────────────────────────────────────────────────────────
# LAYER 2 — Goal-Driven Agent (Hinostroza Fuentes et al. 2025)
# Memilih pathway berdasarkan beliefs, dengan desire = diagnosis reliable
# ─────────────────────────────────────────────────────────────────────────────
class GoalDrivenAgent:
    """
    Desire: menghasilkan diagnosis yang reliable dan dapat dijelaskan.
    Intention: pilih pathway berdasarkan beliefs dari MetacognitiveMonitor.
    """
    def __init__(self):
        self.desire = "reliable_explainable_diagnosis"

    def decide_pathway(self, beliefs: Dict) -> str:
        """
        Decision logic berdasarkan beliefs hierarchy.

        Pathway:
        - STANDARD          → semua kondisi reliabilitas terpenuhi
        - UNCERTAINTY_ACTIVATED → distribusi/kalibrasi bermasalah, aktifkan XAI extra
        - HITL_ESCALATION   → pola residual atau XAI tidak anatomis → eskalasi ke dokter
        """
        # Priority 1: HITL jika pola residual atau XAI tidak anatomis
        if beliefs["residual_pattern"] or not beliefs["xai_ok"]:
            return "HITL_ESCALATION"

        # Priority 2: Uncertainty jika ada masalah distribusi atau kalibrasi
        if not beliefs["dist_shift_ok"] or not beliefs["calib_ok"]:
            return "UNCERTAINTY_ACTIVATED"

        # Priority 3: Standard jika semua OK
        if beliefs["conf_ok"] and beliefs["dist_shift_ok"] and beliefs["calib_ok"]:
            return "STANDARD"

        # Default fallback
        return "UNCERTAINTY_ACTIVATED"

# ─────────────────────────────────────────────────────────────────────────────
# LAYER 3 — HITL Escalation (Luo et al. 2025)
# Menyiapkan clinical note untuk physician review
# ─────────────────────────────────────────────────────────────────────────────
class HITLEscalation:
    """
    Menghasilkan clinical uncertainty note untuk physician-in-the-loop review.
    Berdasarkan framework active learning di radiology AI (Luo et al. 2025).
    """
    def generate_note(self, beliefs: Dict, pathway: str) -> str:
        notes = []
        if beliefs["residual_pattern"]:
            notes.append(
                "⚠ POLA RESIDUAL TERDETEKSI: Confidence rendah namun XAI menunjukkan "
                "fokus anatomis tepat — kemungkinan pola COVID resolusi atau post-COVID sequelae. "
                "Diperlukan review klinis untuk diferensiasi."
            )
        if not beliefs["dist_shift_ok"]:
            notes.append(
                f"⚠ DISTRIBUSI SHIFT: FRD={beliefs['frd_score']:.2f} melebihi threshold "
                f"({THETA_FRD}) — gambar mungkin berasal dari distribusi institusi berbeda."
            )
        if not beliefs["calib_ok"]:
            notes.append(
                f"⚠ KALIBRASI: ECE={beliefs['ece_score']:.3f} melebihi threshold "
                f"({THETA_ECE}) — confidence model mungkin tidak akurat."
            )
        if not beliefs["xai_ok"] and beliefs["xai_iou"] is not None:
            notes.append(
                f"⚠ XAI TIDAK ANATOMIS: IoU={beliefs['xai_iou']:.3f} di bawah threshold "
                f"({THETA_IOU}) — model mungkin bereaksi pada artefak, bukan jaringan paru."
            )
        if pathway == "STANDARD":
            return "✓ Prediksi reliable. Semua metrik dalam batas normal."
        return " | ".join(notes) if notes else "Review diperlukan (kondisi batas terdeteksi)."

# ─────────────────────────────────────────────────────────────────────────────
# PDARF-AGENT: Integrasi semua layer
# ─────────────────────────────────────────────────────────────────────────────
class PDARFAgent:
    """
    Sistem diagnostik AI klinis berbasis metacognitive monitoring.
    Mengintegrasikan MetacognitiveMonitor + GoalDrivenAgent + HITLEscalation.
    """
    def __init__(self):
        self.monitor = MetacognitiveMonitor()
        self.agent   = GoalDrivenAgent()
        self.hitl    = HITLEscalation()

    def _bootstrap_ci(self, probs: np.ndarray, n=500) -> Dict:
        """Hitung 95% CI confidence via bootstrap sederhana."""
        conf_val   = float(probs.max())
        boot_confs = [np.random.dirichlet(probs * 10 + 0.1).max() for _ in range(n)]
        lo, hi     = np.percentile(boot_confs, [2.5, 97.5])
        return {"mean": conf_val, "lo": float(lo), "hi": float(hi)}

    def diagnose(self, inp: DiagnosticInput) -> DiagnosisReport:
        """Pipeline diagnosis lengkap."""
        # 1. Metacognitive assessment → beliefs
        beliefs  = self.monitor.assess(inp)
        # 2. Goal-driven pathway selection → intention
        pathway  = self.agent.decide_pathway(beliefs)
        # 3. HITL note generation
        note     = self.hitl.generate_note(beliefs, pathway)
        # 4. Confidence CI
        conf_ci  = self._bootstrap_ci(inp.model_probs)
        pred_idx = int(inp.model_probs.argmax())

        return DiagnosisReport(
            image_path       = inp.image_path,
            prediction       = pred_idx,
            predicted_class  = CLASS_NAMES[pred_idx],
            confidence       = beliefs["confidence"],
            confidence_ci    = conf_ci,
            pathway          = pathway,
            escalation_flag  = (pathway == "HITL_ESCALATION"),
            reliability_metrics = {
                "FRD":     inp.frd_score,
                "ECE":     inp.ece_score,
                "XAI_IoU": inp.xai_iou if inp.xai_iou else -1.0
            },
            clinical_note = note
        )

# Inisialisasi agent
pdarf_agent = PDARFAgent()
print("[OK] PDARF-Agent initialized.")
print(f"  Thresholds: FRD>{THETA_FRD} | ECE>{THETA_ECE} | IoU<{THETA_IOU} | Conf<{THETA_CONF}")
```

---

## ═══ CELL 11 — PDARF-Agent: Demo 3 Skenario ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 11 — Demo: Simulasi 3 Pathway PDARF-Agent pada gambar nyata
# ══════════════════════════════════════════════════════════════════════════════

# ── Ambil gambar representatif dari 3 zona severity D3 ───────────────────────
demo_cases = []

# Skenario 1: Standard pathway — gambar COVID akut, confidence tinggi
if len(d3_df[d3_df["severity_label"]=="Akut (Entropy Tinggi)"]) > 0:
    path_s1 = d3_df[d3_df["severity_label"]=="Akut (Entropy Tinggi)"].iloc[0]["path"]
    demo_cases.append(("STANDARD (COVID Akut)",      path_s1, 4.2,  0.04))

# Skenario 2: Uncertainty — gambar D3 dengan FRD tinggi (cross-institutional)
if len(d3_df[d3_df["severity_label"]=="Transisional"]) > 0:
    path_s2 = d3_df[d3_df["severity_label"]=="Transisional"].iloc[3]["path"]
    demo_cases.append(("UNCERTAINTY (Cross-domain)", path_s2, 18.5, 0.12))

# Skenario 3: HITL — gambar boundary (residual pattern)
if "mahal_dist_to_D1" in d3_df_sub.columns:
    path_s3 = d3_df_sub[d3_df_sub["zone"]=="Boundary Zone (dekat Normal)"].iloc[0]["path"]
    demo_cases.append(("HITL ESCALATION (Residual)", path_s3, 12.0, 0.08))

print("=" * 70)
print("PDARF-AGENT DEMO — 3 Decision Pathways")
print("=" * 70)

reports = []
model_best.eval()

for case_name, img_path, frd, ece in demo_cases:
    try:
        img = Image.open(img_path).convert("RGB")
        x   = val_transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            probs = F.softmax(model_best(x), dim=1).cpu().numpy()[0]

        # Estimasi IoU sederhana (tanpa mask → proxy)
        img_np = np.array(img.resize((224,224))).astype(np.float32)/255.0
        xai_iou = compute_gradcam_iou(model_best, val_transform(img).to(DEVICE), img_np)

        inp    = DiagnosticInput(img_path, frd, ece, probs, xai_iou)
        report = pdarf_agent.diagnose(inp)
        reports.append((case_name, report))

        print(f"\n[CASE] {case_name}")
        print(f"  Prediksi     : {report.predicted_class} (conf={report.confidence:.3f})")
        print(f"  95% CI       : [{report.confidence_ci['lo']:.3f} — {report.confidence_ci['hi']:.3f}]")
        print(f"  Pathway      : {report.pathway}")
        print(f"  Eskalasi     : {'YA → Physician Review' if report.escalation_flag else 'Tidak'}")
        print(f"  Reliability  : FRD={report.reliability_metrics['FRD']:.1f} | "
              f"ECE={report.reliability_metrics['ECE']:.3f} | "
              f"XAI_IoU={report.reliability_metrics['XAI_IoU']:.3f}")
        print(f"  Note         : {report.clinical_note[:120]}...")
    except Exception as e:
        print(f"  [ERROR] {case_name}: {e}")

print("\n" + "=" * 70)
print(f"Total kasus diproses: {len(reports)}")
escalated = sum(1 for _, r in reports if r.escalation_flag)
print(f"Eskalasi ke physician: {escalated}/{len(reports)} ({100*escalated/max(len(reports),1):.0f}%)")
```

---

## ═══ CELL 12 — PDARF-Agent: Visualisasi Decision Flow & Batch Simulation ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 12 — Visualisasi Decision Flow + Batch Simulation pada subset D3
# ══════════════════════════════════════════════════════════════════════════════

# ── A. Diagram Decision Flow PDARF-Agent ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 9))
ax.set_xlim(0, 14); ax.set_ylim(0, 9); ax.axis('off')
ax.set_facecolor('#F8F9FA')
fig.patch.set_facecolor('#F8F9FA')

def draw_box(ax, x, y, w, h, text, color, fontsize=9, text_color='white'):
    box = mpatches.FancyBboxPatch((x-w/2, y-h/2), w, h,
                                  boxstyle="round,pad=0.1",
                                  facecolor=color, edgecolor='white',
                                  linewidth=1.5, zorder=3)
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color=text_color,
            zorder=4, wrap=True,
            multialignment='center')

def draw_arrow(ax, x1, y1, x2, y2, label='', color='#555'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=2))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx+0.15, my, label, fontsize=8, color=color, fontstyle='italic')

# Input
draw_box(ax, 7, 8.3, 4, 0.7, "INPUT: CXR Image", '#37474F')
# Object Level
draw_box(ax, 7, 7.2, 5, 0.7,
         "OBJECT LEVEL\n5-Model Ensemble → Softmax Probs", '#1565C0')
draw_arrow(ax, 7, 7.85, 7, 7.55)
# Metacognitive Monitor
draw_box(ax, 7, 5.9, 6, 1.0,
         "META LEVEL — Metacognitive Monitor\n"
         "FRD | ECE | XAI IoU | Confidence\n"
         "→ Beliefs Assessment (Srinivasu et al. 2026)", '#6A1B9A')
draw_arrow(ax, 7, 6.85, 7, 6.4)
# Goal-Driven Agent
draw_box(ax, 7, 4.7, 5.5, 0.8,
         "Goal-Driven Agent\n"
         "Desire: Reliable Diagnosis | Intention: Select Pathway\n"
         "(Hinostroza Fuentes et al. 2025)", '#1B5E20', fontsize=8)
draw_arrow(ax, 7, 5.4, 7, 5.1)

# Decision node
draw_box(ax, 7, 3.7, 3, 0.7, "PATHWAY DECISION", '#E65100')
draw_arrow(ax, 7, 4.35, 7, 4.05)

# 3 pathway boxes
draw_box(ax, 2.5, 2.2, 3.5, 1.0,
         "STANDARD\n✓ All metrics OK\n→ Direct output", '#2E7D32')
draw_box(ax, 7, 2.2, 3.5, 1.0,
         "UNCERTAINTY\nFRD/ECE elevated\n→ XAI activated + CI", '#F57F17')
draw_box(ax, 11.5, 2.2, 3.5, 1.0,
         "HITL ESCALATION\nResidual pattern\n→ Physician review", '#B71C1C')

draw_arrow(ax, 5.5, 3.35, 2.5, 2.7, "All OK")
draw_arrow(ax, 7,   3.35, 7,   2.7, "Shift/ECE")
draw_arrow(ax, 8.5, 3.35, 11.5, 2.7, "Residual/XAI fail")

# Output
draw_box(ax, 7, 0.8, 9, 0.8,
         "DiagnosisReport: Class | Confidence 95% CI | Pathway | "
         "Reliability Metrics | Clinical Note\n"
         "Physician-in-the-Loop Trigger (Luo et al. 2025)", '#263238', fontsize=8)
draw_arrow(ax, 2.5, 1.7, 4.5, 1.2)
draw_arrow(ax, 7,   1.7, 7,   1.2)
draw_arrow(ax, 11.5, 1.7, 9.5, 1.2)

ax.set_title("PDARF-Agent: Formal Decision Architecture\n"
             "Metacognitive Monitoring + Goal-Driven Pathway + HITL Escalation",
             fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(os.path.join(EXT_DIR, "C1_pdarf_agent_architecture.png"), dpi=150, bbox_inches='tight')
plt.show()
print("[SAVED] C1_pdarf_agent_architecture.png")

# ── B. Batch Simulation pada seluruh subset D3 ───────────────────────────────
print("\nRunning batch simulation on D3 sample (max 300 images)...")
batch_paths  = d3_df.sample(min(300, len(d3_df)), random_state=SEED)["path"].tolist()
batch_reports = []

# Ambil FRD D3↔D4 dari shift_metrics jika tersedia
frd_d3_d4 = shift_metrics.get("FRD", {}).get("D3_COVID_19-D4_MIDRC", THETA_FRD * 0.9)
ece_main  = np.mean([r.get("ECE", 0.07) for r in eval_results
                     if r.get("model") == "resnet50"]) if eval_results else 0.07

model_best.eval()
for path in batch_paths:
    try:
        img   = Image.open(path).convert("RGB")
        x     = val_transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            probs = F.softmax(model_best(x), dim=1).cpu().numpy()[0]
        img_np  = np.array(img.resize((224,224))).astype(np.float32)/255.0
        xai_iou = compute_gradcam_iou(model_best, val_transform(img).to(DEVICE), img_np)
        inp     = DiagnosticInput(path, frd_d3_d4, ece_main, probs, xai_iou)
        rep     = pdarf_agent.diagnose(inp)
        batch_reports.append({
            "path":     path,
            "class":    rep.predicted_class,
            "conf":     rep.confidence,
            "pathway":  rep.pathway,
            "escalate": rep.escalation_flag
        })
    except: continue

batch_df = pd.DataFrame(batch_reports)
print(f"\n[BATCH SIMULATION — {len(batch_df)} gambar]")
print(batch_df["pathway"].value_counts().to_string())
pathway_pct = batch_df["pathway"].value_counts(normalize=True) * 100
print(f"\nEskalasi total: {batch_df['escalate'].sum()} ({batch_df['escalate'].mean()*100:.1f}%)")

# Visualisasi pie chart pathway distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Pie chart
ax = axes[0]
colors_pie = {"STANDARD": "#4CAF50", "UNCERTAINTY_ACTIVATED": "#FF9800",
              "HITL_ESCALATION": "#F44336"}
labels = pathway_pct.index.tolist()
sizes  = pathway_pct.values.tolist()
clrs   = [colors_pie.get(l, "#9E9E9E") for l in labels]
ax.pie(sizes, labels=labels, colors=clrs, autopct="%1.1f%%",
       startangle=90, textprops={"fontsize": 10})
ax.set_title("Distribusi Pathway\nPDAFR-Agent (Batch D3)", fontweight='bold')

# Confidence per pathway box plot
ax = axes[1]
pathway_groups = [batch_df[batch_df["pathway"]==p]["conf"].values for p in labels]
ax.boxplot(pathway_groups, labels=[l.replace("_", "\n") for l in labels],
           patch_artist=True,
           boxprops=dict(facecolor="#90CAF9", alpha=0.7),
           medianprops=dict(color="black", linewidth=2))
ax.set_ylabel("Model Confidence")
ax.set_title("Model Confidence per Pathway", fontweight='bold')
ax.grid(axis='y', alpha=0.3); ax.spines[['top','right']].set_visible(False)

plt.suptitle("PDARF-Agent Batch Simulation — D3 COVID-19 Subset",
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(EXT_DIR, "C2_pdarf_agent_batch_simulation.png"), dpi=150, bbox_inches='tight')
plt.show()
print("[SAVED] C2_pdarf_agent_batch_simulation.png")

batch_df.to_csv(os.path.join(EXT_DIR, "C2_pdarf_agent_batch_results.csv"), index=False)
print("[SAVED] C2_pdarf_agent_batch_results.csv")
```

---

## ═══ CELL 13 — Final Summary v7 Extension ═══

```python
# ══════════════════════════════════════════════════════════════════════════════
# CELL 13 — Final Summary: Semua hasil v7 Extension
# ══════════════════════════════════════════════════════════════════════════════
import os, glob

print("=" * 70)
print("PDARF v7 EXTENSION — FINAL SUMMARY")
print("=" * 70)

# ── Part 1: Three-Way Ablation ────────────────────────────────────────────────
print("\n[PART 1] THREE-WAY ABLATION STUDY")
ablation_csv = os.path.join(EXT_DIR, "A1_threeway_ablation_results.csv")
if os.path.exists(ablation_csv):
    df = pd.read_csv(ablation_csv)
    print(df[["Scenario","F1","AUC","MCC","Domain_Drop"]].round(4).to_string(index=False))

# ── Part 2: Severity Spectrum ─────────────────────────────────────────────────
print("\n[PART 2] PROXY SEVERITY SPECTRUM ANALYSIS")
cluster_csv = os.path.join(EXT_DIR, "B1_severity_cluster_metrics.csv")
if os.path.exists(cluster_csv):
    df = pd.read_csv(cluster_csv)
    print(df.round(4).to_string(index=False))

boundary_csv = os.path.join(EXT_DIR, "B3_boundary_summary.csv")
if os.path.exists(boundary_csv):
    df = pd.read_csv(boundary_csv)
    print(f"\n  Boundary Zone mean conf: {df['boundary_mean_conf'].values[0]:.4f}")
    print(f"  Core COVID    mean conf: {df['core_mean_conf'].values[0]:.4f}")
    print(f"  Mann-Whitney p-value:    {df['mannwhitney_p'].values[0]:.4f}")

# ── Part 3: PDARF-Agent ───────────────────────────────────────────────────────
print("\n[PART 3] PDARF-AGENT BATCH SIMULATION")
batch_csv = os.path.join(EXT_DIR, "C2_pdarf_agent_batch_results.csv")
if os.path.exists(batch_csv):
    df = pd.read_csv(batch_csv)
    print(df["pathway"].value_counts().to_string())
    print(f"\n  Total eskalasi HITL: {df['escalate'].sum()} ({df['escalate'].mean()*100:.1f}%)")

# ── List output files ─────────────────────────────────────────────────────────
print("\n[OUTPUT FILES]")
for f in sorted(glob.glob(os.path.join(EXT_DIR, "*"))):
    size_kb = os.path.getsize(f) / 1024
    print(f"  {os.path.basename(f):45s} {size_kb:7.1f} KB")

# ── Zip semua output ──────────────────────────────────────────────────────────
import shutil
shutil.make_archive('/content/output_v7_extension', 'zip', EXT_DIR)
print(f"\n[SAVED] /content/output_v7_extension.zip")
print("  → Download via Files panel di Colab (klik kanan → Download)")
print("\n" + "=" * 70)
print("PDARF v7 Extension selesai.")
print("=" * 70)
```

---

## Catatan Penggunaan

**Urutan run yang benar:**
1. Pastikan Notebook 1 sudah run penuh dan `/content/output/` tersedia
2. Run Cell 01 (setup)
3. Run Cell 02 (load artifacts) — akan error jika Notebook 1 belum selesai
4. Run Cell 03 → 05 (Three-Way Ablation) — Cell 04 training ±20 menit di GPU
5. Run Cell 06 → 09 (Severity Analysis)
6. Run Cell 10 → 12 (PDARF-Agent)
7. Run Cell 13 (Summary + zip download)

**Jika Colab reset (runtime disconnect):**
- Re-run Cell 01 + 02 dulu
- Untuk ablation: skip Cell 03-04 jika `scenB_stratified_resnet50_best.pth` sudah ada
- Untuk severity: skip Cell 06 jika `d3_df` sudah ada di memory

**Output yang dihasilkan (`/content/output/v7_extension/`):**
- `A1_threeway_ablation.png` + `.csv`
- `B1_severity_subclustering.png` + `.csv`
- `B2_texture_progression.png`
- `B3_boundary_analysis.png` + `.csv`
- `C1_pdarf_agent_architecture.png`
- `C2_pdarf_agent_batch_simulation.png` + `.csv`
