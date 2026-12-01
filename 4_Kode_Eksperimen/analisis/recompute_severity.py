"""
Recompute the v7 proxy-severity-spectrum analyses locally from the on-disk
K-Means split (output v6/split_dataset/test) and the trained ResNet-50
(output v6/models/resnet50_best.pth), replicating notebook v7 cells 06-09.

Outputs (this folder):
  D3_per_image.csv      per-image radiomic features, cluster, confidence, Mahalanobis, zone, PCA-2
  D1_pca.csv            D1 Normal PCA-2 coordinates (for the boundary plot)
  cluster_metrics.csv   per-cluster summary (Table 7)
  stats.json            every test statistic used in the manuscript
"""
import os, sys, io, glob, json, random, warnings
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy import stats as st

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() - 1))

BASE   = r"D:\UPJ\SEM 7\Tugas Akhir"
SPLIT  = os.path.join(BASE, "output v6 (utama 1)", "split_dataset", "test")
MODEL  = os.path.join(BASE, "output v6 (utama 1)", "models", "resnet50_best.pth")
OUT    = os.path.dirname(os.path.abspath(__file__))

# ── radiomic features (identical to v6 extract_radiomic_features / v7 extract_severity_features)
def extract_severity_features(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    img_r = cv2.resize(img, (128, 128)).astype(np.float32) / 255.0
    hist, _ = np.histogram(img_r.flatten(), bins=16, range=(0, 1))
    hist_norm = hist.astype(np.float32) / (hist.sum() + 1e-8)
    mean_v, std_v, median_v = np.mean(img_r), np.std(img_r), np.median(img_r)
    q25, q75 = np.percentile(img_r, 25), np.percentile(img_r, 75)
    hist_nz = hist_norm[hist_norm > 0]
    entropy = -np.sum(hist_nz * np.log2(hist_nz + 1e-8))
    dx, dy = np.diff(img_r, axis=1), np.diff(img_r, axis=0)
    homogeneity = 1.0 / (1.0 + np.mean(dx**2) + np.mean(dy**2) + 1e-8)
    feat = np.concatenate([hist_norm, [mean_v, std_v, median_v, q25, q75]])
    return dict(path=path, features=feat, entropy=float(entropy), homogeneity=float(homogeneity),
                mean=float(mean_v), std=float(std_v))

def list_imgs(d):
    return sorted(glob.glob(os.path.join(d, "*.png")) + glob.glob(os.path.join(d, "*.jpg")))

# ── model (v6 get_model("resnet50"))
def get_model(num_classes=3):
    m = models.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, num_classes))
    return m

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

@torch.no_grad()
def predict(model, paths, bs=32):
    probs = []
    for i in range(0, len(paths), bs):
        xb = torch.stack([val_transform(Image.open(p).convert("RGB")) for p in paths[i:i+bs]])
        probs.append(F.softmax(model(xb), dim=1).numpy())
        print(f"  inference {min(i+bs, len(paths))}/{len(paths)}", flush=True)
    return np.vstack(probs)

# ═════════════════════════════════════════════════════════════════════════════
print("[1/5] D3 radiomic features")
d3_paths = list_imgs(os.path.join(SPLIT, "D3_COVID_19"))
d3_recs  = [r for r in (extract_severity_features(p) for p in d3_paths) if r is not None]
d3_df    = pd.DataFrame([{k: v for k, v in r.items() if k != "features"} for r in d3_recs])
d3_feats = np.array([r["features"] for r in d3_recs])
print(f"  D3 n={len(d3_df)}  features={d3_feats.shape}")

print("[2/5] ResNet-50 inference on D3")
model = get_model(); model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True)); model.eval()
P = predict(model, d3_df["path"].tolist())
d3_df["confidence"] = P.max(axis=1)
d3_df["pred"]       = P.argmax(axis=1)
d3_df["p_covid"]    = P[:, 2]

print("[3/5] K-Means K=3 severity sub-clustering")
feats_norm = StandardScaler().fit_transform(d3_feats)
km = KMeans(n_clusters=3, random_state=SEED, n_init=15).fit(feats_norm)
d3_df["cluster"] = km.labels_
order = d3_df.groupby("cluster")["entropy"].mean().sort_values().index
label_map = {order[0]: "Residual", order[1]: "Transitional", order[2]: "Acute"}
d3_df["severity"] = d3_df["cluster"].map(label_map)

cl_rows, conf_by = [], {}
for lbl in ["Acute", "Transitional", "Residual"]:
    s = d3_df[d3_df["severity"] == lbl]
    conf_by[lbl] = s["confidence"].values
    cl_rows.append(dict(cluster=lbl, n=len(s), mean_entropy=s["entropy"].mean(),
                        mean_homogeneity=s["homogeneity"].mean(), mean_intensity=s["mean"].mean(),
                        std_intensity=s["std"].mean(), model_confidence=s["confidence"].mean(),
                        conf_std=s["confidence"].std(ddof=0), covid_accuracy=(s["pred"] == 2).mean()))
cluster_df = pd.DataFrame(cl_rows)
print(cluster_df.round(4).to_string(index=False))

kw_H, kw_p = st.kruskal(*conf_by.values())
posthoc = []
labs = list(conf_by)
for i in range(3):
    for j in range(i+1, 3):
        a, b = conf_by[labs[i]], conf_by[labs[j]]
        U, p = st.mannwhitneyu(a, b, alternative="two-sided")
        d = (a.mean() - b.mean()) / (np.sqrt((a.std()**2 + b.std()**2) / 2) + 1e-8)
        posthoc.append(dict(pair=f"{labs[i]} vs {labs[j]}", U=float(U), p=float(p),
                            significant_bonferroni=bool(p < 0.05/3), cohens_d=float(d)))
print(f"  Kruskal-Wallis H={kw_H:.4f} p={kw_p:.4g}")
for r in posthoc: print(f"  {r['pair']:28s} p={r['p']:.4g} d={r['cohens_d']:.3f}")

print("[4/5] Texture progression (all D3)")
rho_all, p_all = st.spearmanr(d3_df["entropy"], d3_df["confidence"])
sub = d3_df.sample(min(200, len(d3_df)), random_state=SEED)      # notebook's n=200 subsample, for parity
rho_200, p_200 = st.spearmanr(sub["entropy"], sub["confidence"])
med = d3_df["entropy"].median()
lo, hi = d3_df[d3_df.entropy <= med]["confidence"].values, d3_df[d3_df.entropy > med]["confidence"].values
mw_U, mw_p = st.mannwhitneyu(lo, hi, alternative="two-sided")
d_lohi = (hi.mean() - lo.mean()) / (np.sqrt((lo.std()**2 + hi.std()**2) / 2) + 1e-8)
print(f"  Spearman (n={len(d3_df)}) rho={rho_all:.4f} p={p_all:.4f} | (n=200) rho={rho_200:.4f} p={p_200:.4f}")
print(f"  low vs high entropy: MW p={mw_p:.4f}, d={d_lohi:.3f}")

print("[5/5] Distributional boundary analysis")
d1_paths = list_imgs(os.path.join(SPLIT, "D1_Normal"))
d1_feats = np.array([r["features"] for r in (extract_severity_features(p) for p in d1_paths) if r is not None])
all_feats = np.vstack([d1_feats, d3_feats])
Z = StandardScaler().fit_transform(all_feats)
pca10 = PCA(n_components=10, random_state=SEED).fit_transform(Z)
d1_pca, d3_pca = pca10[:len(d1_feats)], pca10[len(d1_feats):]
mu = d1_pca.mean(axis=0)
cov_inv = np.linalg.inv(np.cov(d1_pca.T) + np.eye(10) * 1e-6)
mahal = np.array([np.sqrt((x - mu) @ cov_inv @ (x - mu)) for x in d3_pca])
thr = np.percentile(mahal, 25)
d3_df["mahalanobis"] = mahal
d3_df["zone"] = np.where(mahal <= thr, "Boundary", "Core")
pca2 = PCA(n_components=2, random_state=SEED).fit_transform(Z)
d3_df["pca1"], d3_df["pca2"] = pca2[len(d1_feats):, 0], pca2[len(d1_feats):, 1]
d1_pca2 = pd.DataFrame(pca2[:len(d1_feats)], columns=["pca1", "pca2"])

bc, cc = d3_df[d3_df.zone == "Boundary"]["confidence"].values, d3_df[d3_df.zone == "Core"]["confidence"].values
bU, bp_less = st.mannwhitneyu(bc, cc, alternative="less")
_, bp_two = st.mannwhitneyu(bc, cc, alternative="two-sided")
bd = (bc.mean() - cc.mean()) / (np.sqrt((bc.std()**2 + cc.std()**2) / 2) + 1e-8)
print(f"  threshold={thr:.4f}  boundary n={len(bc)} conf={bc.mean():.4f}±{bc.std():.4f} | core n={len(cc)} conf={cc.mean():.4f}±{cc.std():.4f}")
print(f"  MW one-sided p={bp_less:.4f}  two-sided p={bp_two:.4f}  Cohen's d={bd:.4f}")

# ── save
d3_df.to_csv(os.path.join(OUT, "D3_per_image.csv"), index=False)
d1_pca2.to_csv(os.path.join(OUT, "D1_pca.csv"), index=False)
cluster_df.to_csv(os.path.join(OUT, "cluster_metrics.csv"), index=False)
stats = dict(
    n_d3=int(len(d3_df)), n_d1=int(len(d1_feats)),
    kruskal_H=float(kw_H), kruskal_p=float(kw_p), posthoc=posthoc,
    spearman_all=dict(n=int(len(d3_df)), rho=float(rho_all), p=float(p_all)),
    spearman_200=dict(n=int(len(sub)), rho=float(rho_200), p=float(p_200)),
    lowhigh_entropy=dict(median_entropy=float(med), low_mean=float(lo.mean()), low_std=float(lo.std()),
                         high_mean=float(hi.mean()), high_std=float(hi.std()), mw_p=float(mw_p), cohens_d=float(d_lohi)),
    boundary=dict(threshold=float(thr), boundary_n=int(len(bc)), boundary_mean=float(bc.mean()), boundary_std=float(bc.std()),
                  core_n=int(len(cc)), core_mean=float(cc.mean()), core_std=float(cc.std()),
                  mw_U=float(bU), mw_p_one_sided=float(bp_less), mw_p_two_sided=float(bp_two), cohens_d=float(bd)),
)
json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=2)
print("\n[DONE] saved to", OUT)
