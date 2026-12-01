import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import scipy.stats
import scipy.linalg
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


def extract_radiomic_features(image_path, bins=16):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (128, 128))
    img = img.astype(np.float32) / 255.0
    hist, _ = np.histogram(img.flatten(), bins=bins, range=(0, 1))
    hist = hist.astype(np.float32) / (hist.sum() + 1e-8)
    stats = [
        np.mean(img),
        np.std(img),
        np.median(img),
        np.percentile(img, 10),
        np.percentile(img, 25),
        np.percentile(img, 75),
        np.percentile(img, 90),
        np.min(img),
        np.max(img),
        np.sum(img > 0.5) / img.size,
    ]
    return np.concatenate([hist, np.array(stats)])


def get_feature_extractor():
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device)


def extract_features(
    dir_path, extractor, transform, max_samples=400, pattern="*.png", use_radiomic=False
):
    feats = []
    imgs = glob.glob(os.path.join(dir_path, "**", pattern), recursive=True)[
        :max_samples
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        for p in imgs:
            try:
                if use_radiomic:
                    f = extract_radiomic_features(p)
                    if f is not None:
                        feats.append(f)
                else:
                    t = transform(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
                    feats.append(extractor(t).cpu().numpy().flatten())
            except:
                pass
    return np.array(feats)


def compute_mmd_pca(x, y, n_components=64):
    from sklearn.decomposition import PCA

    combined = np.vstack([x, y])
    pca = PCA(n_components=min(n_components, combined.shape[1], combined.shape[0] - 1))
    combined_r = pca.fit_transform(combined)
    xr = combined_r[: len(x)]
    yr = combined_r[len(x) :]
    xt, yt = (
        torch.tensor(xr, dtype=torch.float32),
        torch.tensor(yr, dtype=torch.float32),
    )
    xx = torch.mm(xt, xt.t())
    yy = torch.mm(yt, yt.t())
    zz = torch.mm(xt, yt.t())
    rx = xx.diag().unsqueeze(0).expand_as(xx)
    ry = yy.diag().unsqueeze(0).expand_as(yy)
    dxx = rx.t() + rx - 2 * xx
    dyy = ry.t() + ry - 2 * yy
    dxy = rx.t() + ry - 2 * zz
    XX = YY = XY = torch.zeros_like(xx)
    for a in [1.0, 2.0, 5.0, 10.0, 20.0]:
        XX += torch.exp(-0.5 * dxx / a)
        YY += torch.exp(-0.5 * dyy / a)
        XY += torch.exp(-0.5 * dxy / a)
    return torch.mean(XX + YY - 2 * XY).item()


def compute_frd(f1, f2, eps=1e-6):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    diff = mu1 - mu2
    cm, _ = scipy.linalg.sqrtm(s1.dot(s2), disp=False)
    if not np.isfinite(cm).all():
        cm = scipy.linalg.sqrtm(
            (s1 + eps * np.eye(s1.shape[0])).dot(s2 + eps * np.eye(s2.shape[0]))
        )
    if np.iscomplexobj(cm):
        cm = cm.real
    return diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(cm)


def compute_kl(f1, f2, bins=50):
    h1, edges = np.histogram(f1.flatten(), bins=bins, density=True)
    h2, _ = np.histogram(f2.flatten(), bins=edges, density=True)
    return scipy.stats.entropy(h1 + 1e-10, h2 + 1e-10)


def generate_shift_visualizations(
    domain_feats_deep, domain_keys, shift_df, results_dir
):
    print("\\nGenerating Shift Visualizations...")

    # 05_shift_heatmap.png
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        "Distribution Shift Matrix — All Domain Pairs", fontsize=13, fontweight="bold"
    )
    n = len(domain_keys)

    for ax, metric, title in zip(
        axes,
        ["MMD", "KL", "FRD"],
        [
            "MMD (Maximum Mean Discrepancy)",
            "KL Divergence",
            "FRD (Fréchet Radiomic Distance)",
        ],
    ):
        mat = np.zeros((n, n))
        for i, da in enumerate(domain_keys):
            for j, db in enumerate(domain_keys):
                if i == j:
                    mat[i, j] = 0
                else:
                    row = shift_df[
                        shift_df["Pair"].str.contains(da)
                        & shift_df["Pair"].str.contains(db)
                    ]
                    if len(row):
                        mat[i, j] = mat[j, i] = row[metric].values[0]
        sns.heatmap(
            mat,
            annot=True,
            fmt=".3f",
            cmap="YlOrRd",
            ax=ax,
            xticklabels=[k.split()[0] for k in domain_keys],
            yticklabels=[k.split()[0] for k in domain_keys],
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(title, fontsize=10)

    plt.tight_layout()
    plt.savefig(
        os.path.join(results_dir, "05_shift_heatmap.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()

    # 06_tsne_4domains.png
    all_feats_list, all_labels_list = [], []
    for dk, dv in domain_feats_deep.items():
        if len(dv) >= 5:
            n_samp = min(150, len(dv))
            all_feats_list.append(dv[:n_samp])
            all_labels_list.extend([dk] * n_samp)

    all_feats_matrix = np.vstack(all_feats_list)
    tsne_result = TSNE(
        n_components=2, random_state=42, perplexity=30, n_iter=1000
    ).fit_transform(all_feats_matrix)

    fig, ax = plt.subplots(figsize=(10, 8))
    palette = ["#2196F3", "#FF9800", "#E91E63", "#4CAF50"]
    label_unique = list(dict.fromkeys(all_labels_list))
    for color, label in zip(palette, label_unique):
        mask = np.array(all_labels_list) == label
        ax.scatter(
            tsne_result[mask, 0],
            tsne_result[mask, 1],
            c=color,
            label=label,
            alpha=0.65,
            s=20,
            edgecolors="none",
        )

    ax.set_title(
        "t-SNE: Feature Space Distribution — 4 Domains", fontsize=13, fontweight="bold"
    )
    ax.set_xlabel("t-SNE Component 1")
    ax.set_ylabel("t-SNE Component 2")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(
        os.path.join(results_dir, "06_tsne_4domains.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()
    print("[SUCCESS] Plots 05 to 06 generated.")


if __name__ == "__main__":
    RESULTS_DIR = r"D:\UPJ\JURNAL SINTA (BARU)\script\output\results"
    SPLIT_DIR = r"D:\UPJ\JURNAL SINTA (BARU)\script\output\v4_split\train"
    TARGET_D4_DIR = r"D:\UPJ\JURNAL SINTA (BARU)\MIDRC_PNG_299x299"
    os.makedirs(RESULTS_DIR, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    extractor = get_feature_extractor()

    print("Extracting features...")
    # Deep features for MMD & t-SNE
    feat_d1 = extract_features(
        os.path.join(SPLIT_DIR, "D1_Normal"), extractor, transform, 300
    )
    feat_d2 = extract_features(
        os.path.join(SPLIT_DIR, "D2_Non_COVID_Pneumonia"), extractor, transform, 300
    )
    feat_d3 = extract_features(
        os.path.join(SPLIT_DIR, "D3_COVID_19"), extractor, transform, 300
    )
    feat_d4 = (
        extract_features(TARGET_D4_DIR, extractor, transform, 300, pattern="*_1.png")
        if os.path.exists(TARGET_D4_DIR)
        else np.array([])
    )

    domain_feats_deep = {
        "D1 Normal": feat_d1,
        "D2 Non-COVID": feat_d2,
        "D3 COVID-19": feat_d3,
        "D4 MIDRC": feat_d4,
    }

    # Radiomic features for FRD
    feat_d1_rad = extract_features(
        os.path.join(SPLIT_DIR, "D1_Normal"), None, None, 300, use_radiomic=True
    )
    feat_d2_rad = extract_features(
        os.path.join(SPLIT_DIR, "D2_Non_COVID_Pneumonia"),
        None,
        None,
        300,
        use_radiomic=True,
    )
    feat_d3_rad = extract_features(
        os.path.join(SPLIT_DIR, "D3_COVID_19"), None, None, 300, use_radiomic=True
    )
    feat_d4_rad = (
        extract_features(
            TARGET_D4_DIR, None, None, 300, pattern="*_1.png", use_radiomic=True
        )
        if os.path.exists(TARGET_D4_DIR)
        else np.array([])
    )

    domain_feats_rad = {
        "D1 Normal": feat_d1_rad,
        "D2 Non-COVID": feat_d2_rad,
        "D3 COVID-19": feat_d3_rad,
        "D4 MIDRC": feat_d4_rad,
    }

    domain_keys = [k for k, v in domain_feats_deep.items() if len(v) > 0]
    pairs = [
        (i, j) for idx, i in enumerate(domain_keys) for j in domain_keys[idx + 1 :]
    ]

    shift_records = []
    for da, db in pairs:
        fa_deep, fb_deep = domain_feats_deep[da], domain_feats_deep[db]
        fa_rad, fb_rad = domain_feats_rad[da], domain_feats_rad[db]

        if len(fa_deep) < 5 or len(fb_deep) < 5:
            continue

        mmd_v = compute_mmd_pca(fa_deep, fb_deep, n_components=64)
        kl_v = compute_kl(fa_deep, fb_deep)
        frd_v = (
            compute_frd(fa_rad, fb_rad) if len(fa_rad) > 5 and len(fb_rad) > 5 else 0.0
        )

        shift_records.append(
            {
                "Pair": f"{da} <> {db}",
                "MMD": round(mmd_v, 4),
                "KL": round(kl_v, 4),
                "FRD": round(frd_v, 2),
            }
        )
        print(f"  {da} <> {db}: MMD={mmd_v:.4f} | KL={kl_v:.4f} | FRD={frd_v:.2f}")

    shift_df = pd.DataFrame(shift_records)
    shift_df.to_csv(
        os.path.join(RESULTS_DIR, "shift_metrics_all_pairs.csv"), index=False
    )

    generate_shift_visualizations(domain_feats_deep, domain_keys, shift_df, RESULTS_DIR)
