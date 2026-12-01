import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    f1_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix,
)

NUM_CLASSES = 3
CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_LIST = ["resnet50", "densenet121", "efficientnet_b3", "vgg16", "vit_b_16"]


class MIDRCDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.img_paths = glob.glob(os.path.join(root_dir, "*_1.png"))
        self.transform, self.label = transform, 2

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        return self.transform(img) if self.transform else img, self.label


def get_model(model_name):
    if model_name == "resnet50":
        m = models.resnet50()
        m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, NUM_CLASSES))
    elif model_name == "densenet121":
        m = models.densenet121()
        m.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(m.classifier.in_features, NUM_CLASSES)
        )
    elif model_name == "efficientnet_b3":
        m = models.efficientnet_b3()
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, NUM_CLASSES)
    elif model_name == "vgg16":
        m = models.vgg16()
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, NUM_CLASSES)
    elif model_name == "vit_b_16":
        m = models.vit_b_16()
        m.heads.head = nn.Linear(m.heads.head.in_features, NUM_CLASSES)
    return m


def compute_ece(probs, labels, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = predictions == labels
    ece = np.zeros(1)
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = confidences > bin_lower
        if bin_lower == bin_lowers[0]:
            in_bin = in_bin | (confidences == bin_lower)
        in_bin = in_bin & (confidences <= bin_upper)
        prop_in_bin = in_bin.astype(float).mean()
        if prop_in_bin.item() > 0:
            accuracy_in_bin = accuracies[in_bin].astype(float).mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return ece.item()


def evaluate_and_calibrate(models_dir, source_loader, target_loader, results_dir):
    print("Evaluating and Calibrating Models...")
    eval_records = []
    ece_records = []

    for m_name in MODEL_LIST:
        model_path = os.path.join(models_dir, f"{m_name}_best.pth")
        if not os.path.exists(model_path):
            continue

        model = get_model(m_name).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()

        # Optimize Temperature for Calibration on Source Test
        all_logits, all_labels = [], []
        with torch.no_grad():
            for inputs, labels in source_loader:
                outputs = model(inputs.to(DEVICE))
                all_logits.extend(outputs.cpu().numpy())
                all_labels.extend(labels.numpy())

        all_logits = np.array(all_logits)
        all_labels = np.array(all_labels)
        all_probs_raw = np.exp(all_logits) / np.exp(all_logits).sum(
            axis=1, keepdims=True
        )
        ece_raw = compute_ece(all_probs_raw, all_labels)

        # Temperature Scaling using line search
        best_t, best_ece = 1.0, ece_raw
        for t in np.linspace(0.5, 3.0, 26):
            scaled_logits = all_logits / t
            probs = np.exp(scaled_logits) / np.exp(scaled_logits).sum(
                axis=1, keepdims=True
            )
            ece_t = compute_ece(probs, all_labels)
            if ece_t < best_ece:
                best_t, best_ece = t, ece_t

        ece_records.append(
            {
                "model": m_name,
                "ECE_raw": ece_raw,
                "ECE_calibrated": best_ece,
                "T_opt": best_t,
            }
        )

        # Evaluate on Source & Target
        for domain, loader in [
            ("Source D1-D3", source_loader),
            ("Target MIDRC D4", target_loader),
        ]:
            if loader is None:
                continue

            d_labels, d_preds, d_probs = [], [], []
            with torch.no_grad():
                for inputs, labels in loader:
                    outputs = (
                        model(inputs.to(DEVICE)) / best_t
                    )  # Apply optimal temperature
                    probs = torch.softmax(outputs, dim=1)
                    d_preds.extend(torch.max(outputs, 1)[1].cpu().numpy())
                    d_labels.extend(labels.cpu().numpy())
                    d_probs.extend(probs.cpu().numpy())

            d_labels, d_preds, d_probs = (
                np.array(d_labels),
                np.array(d_preds),
                np.array(d_probs),
            )
            f1 = f1_score(d_labels, d_preds, average="weighted", zero_division=0)
            mcc = matthews_corrcoef(d_labels, d_preds)

            cm = confusion_matrix(d_labels, d_preds, labels=range(NUM_CLASSES))
            tp = np.diag(cm)
            fp = cm.sum(axis=0) - tp
            fn = cm.sum(axis=1) - tp
            tn = cm.sum() - (fp + fn + tp)
            sensitivity = np.mean(tp / np.maximum((tp + fn), 1))
            specificity = np.mean(tn / np.maximum((tn + fp), 1))
            try:
                roc_auc = roc_auc_score(d_labels, d_probs, multi_class="ovr")
            except:
                roc_auc = 0.0

            eval_records.append(
                {
                    "model": m_name,
                    "domain": domain,
                    "F1": f1,
                    "MCC": mcc,
                    "Sensitivity": sensitivity,
                    "Specificity": specificity,
                    "AUC_ROC": roc_auc,
                }
            )

    eval_df = pd.DataFrame(eval_records)
    ece_df = pd.DataFrame(ece_records)

    eval_df.to_csv(os.path.join(results_dir, "eval_metrics_v4.csv"), index=False)
    ece_df.to_csv(os.path.join(results_dir, "ece_metrics_v4.csv"), index=False)

    generate_evaluation_plots(eval_df, ece_df, models_dir, source_loader, results_dir)


def generate_evaluation_plots(eval_df, ece_df, models_dir, source_loader, results_dir):
    print("\\nGenerating Evaluation Visualizations...")

    # 14_reliability_diagrams.png
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle(
        "Reliability Diagrams: Before & After Temperature Scaling",
        fontsize=14,
        fontweight="bold",
    )

    for col, m_name in enumerate(MODEL_LIST):
        if m_name not in ece_df["model"].values:
            continue
        row_ece = ece_df[ece_df["model"] == m_name].iloc[0]

        model = get_model(m_name).to(DEVICE)
        model.load_state_dict(
            torch.load(
                os.path.join(models_dir, f"{m_name}_best.pth"), map_location=DEVICE
            )
        )
        model.eval()
        logits, labels = [], []
        with torch.no_grad():
            for i, l in source_loader:
                logits.extend(model(i.to(DEVICE)).cpu().numpy())
                labels.extend(l.numpy())
        logits, labels = np.array(logits), np.array(labels)

        probs_raw = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        scaled_logits = logits / row_ece["T_opt"]
        probs_cal = np.exp(scaled_logits) / np.exp(scaled_logits).sum(1, keepdims=True)

        for r, (probs, title) in enumerate(
            [
                (probs_raw, f"Raw (ECE={row_ece['ECE_raw']:.3f})"),
                (
                    probs_cal,
                    f"Calibrated T={row_ece['T_opt']:.1f}\\n(ECE={row_ece['ECE_calibrated']:.3f})",
                ),
            ]
        ):
            ax = axes[r][col]
            conf = probs.max(1)
            pred = probs.argmax(1)
            correct = (pred == labels).astype(float)
            bins = np.linspace(0, 1, 11)
            bin_accs, bin_confs = [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                mask = (conf > lo) & (conf <= hi)
                if mask.sum() > 0:
                    bin_accs.append(correct[mask].mean())
                    bin_confs.append(conf[mask].mean())
                else:
                    bin_accs.append(0)
                    bin_confs.append((lo + hi) / 2)

            ax.bar(
                bin_confs,
                bin_accs,
                width=0.08,
                alpha=0.7,
                color="#2196F3",
                edgecolor="white",
                label="Accuracy",
            )
            ax.bar(
                bin_confs,
                bin_confs,
                width=0.08,
                alpha=0.3,
                color="red",
                edgecolor="white",
                label="Confidence",
            )
            ax.plot(
                [0, 1],
                [0, 1],
                "--",
                color="black",
                linewidth=1,
                label="Perfect calibration",
            )
            ax.set_xlabel("Confidence")
            ax.set_ylabel("Accuracy" if col == 0 else "")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(f"{m_name}\\n{title}", fontsize=9)
            if col == 0 and r == 0:
                ax.legend(fontsize=6)
            ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(
        os.path.join(results_dir, "14_reliability_diagrams.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # 15_ece_comparison.png
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(ece_df))
    w = 0.35
    ax.bar(
        x - w / 2,
        ece_df["ECE_raw"],
        w,
        label="ECE (raw)",
        color="#E57373",
        edgecolor="white",
    )
    ax.bar(
        x + w / 2,
        ece_df["ECE_calibrated"],
        w,
        label="ECE (calibrated)",
        color="#4CAF50",
        edgecolor="white",
    )
    for xi, (raw, cal) in zip(x, zip(ece_df["ECE_raw"], ece_df["ECE_calibrated"])):
        ax.text(
            xi - w / 2,
            raw + 0.002,
            f"{raw:.3f}",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#C62828",
        )
        ax.text(
            xi + w / 2,
            cal + 0.002,
            f"{cal:.3f}",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#2E7D32",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(ece_df["model"], rotation=15)
    ax.set_ylabel("Expected Calibration Error (↓ better)")
    ax.set_title(
        "ECE Before vs After Temperature Scaling", fontsize=12, fontweight="bold"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(
        os.path.join(results_dir, "15_ece_comparison.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()

    # 16_cross_domain_heatmap.png
    metrics_to_show = ["F1", "MCC", "Sensitivity", "Specificity", "AUC_ROC"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Cross-Domain Performance Heatmap (Source D1-D3 | Target MIDRC D4)",
        fontsize=13,
        fontweight="bold",
    )
    for ax, domain in zip(axes, ["Source D1-D3", "Target MIDRC D4"]):
        sub = eval_df[eval_df["domain"] == domain].set_index("model")[metrics_to_show]
        if sub.empty:
            continue
        sns.heatmap(
            sub.T,
            annot=True,
            fmt=".3f",
            cmap="RdYlGn",
            ax=ax,
            vmin=0,
            vmax=1,
            linewidths=0.5,
            linecolor="white",
        )
        ax.set_title(domain, fontsize=11)
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(
        os.path.join(results_dir, "16_cross_domain_heatmap.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # 17_radar_chart.png
    source_sub = eval_df[eval_df["domain"] == "Source D1-D3"]
    if not source_sub.empty:
        N = len(metrics_to_show)
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist() + [0]
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_thetagrids(
            np.degrees(np.linspace(0, 2 * np.pi, N, endpoint=False)),
            metrics_to_show,
            fontsize=11,
        )
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
        for i, (_, row) in enumerate(source_sub.iterrows()):
            vals = [row.get(m, 0) for m in metrics_to_show]
            vals_plot = vals + [vals[0]]
            ax.plot(
                angles,
                vals_plot,
                "o-",
                linewidth=2,
                color=colors[i % len(colors)],
                markersize=5,
                label=row["model"],
            )
            ax.fill(angles, vals_plot, alpha=0.08, color=colors[i % len(colors)])
        ax.set_ylim(0, 1)
        ax.grid(color="gray", alpha=0.3)
        ax.set_title(
            "Model Performance Radar Chart\\n(Source Domain D1-D3)",
            fontsize=13,
            fontweight="bold",
            pad=20,
        )
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), fontsize=10)
        plt.tight_layout()
        plt.savefig(
            os.path.join(results_dir, "17_radar_chart.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    # 18_domain_drop.png
    if len(eval_df[eval_df["domain"] == "Target MIDRC D4"]) > 0:
        src = eval_df[eval_df["domain"] == "Source D1-D3"].set_index("model")
        tgt = eval_df[eval_df["domain"] == "Target MIDRC D4"].set_index("model")
        common_models = src.index.intersection(tgt.index)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle(
            "Performance Drop: Source → Target Domain", fontsize=13, fontweight="bold"
        )
        for ax, metric in zip(axes, ["F1", "Sensitivity", "AUC_ROC"]):
            drops = [src.loc[m, metric] - tgt.loc[m, metric] for m in common_models]
            x = np.arange(len(common_models))
            bars = ax.bar(
                x,
                drops,
                color=["#E57373" if d > 0 else "#4CAF50" for d in drops],
                edgecolor="white",
            )
            for bar, val in zip(bars, drops):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{val:+.3f}",
                    ha="center",
                    fontsize=9,
                    fontweight="bold",
                )
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(list(common_models), rotation=20, fontsize=9)
            ax.set_title(f"{metric} Drop (Source − Target)")
            ax.set_ylabel("Δ Score")
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(
            os.path.join(results_dir, "18_domain_drop.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    print("[SUCCESS] Plots 14 to 18 generated.")


if __name__ == "__main__":
    MODELS_DIR = r"D:\UPJ\JURNAL SINTA (BARU)\script\output\models"
    SPLIT_DIR = r"D:\UPJ\JURNAL SINTA (BARU)\script\output\v4_split\test"
    TARGET_D4_DIR = r"D:\UPJ\JURNAL SINTA (BARU)\MIDRC_PNG_299x299"
    RESULTS_DIR = r"D:\UPJ\JURNAL SINTA (BARU)\script\output\results"

    os.makedirs(RESULTS_DIR, exist_ok=True)

    val_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    source_dataset = datasets.ImageFolder(SPLIT_DIR, transform=val_transform)
    source_loader = DataLoader(
        source_dataset, batch_size=32, shuffle=False, num_workers=2
    )

    target_loader = None
    if os.path.exists(TARGET_D4_DIR):
        target_loader = DataLoader(
            MIDRCDataset(TARGET_D4_DIR, transform=val_transform), batch_size=32
        )

    evaluate_and_calibrate(MODELS_DIR, source_loader, target_loader, RESULTS_DIR)
