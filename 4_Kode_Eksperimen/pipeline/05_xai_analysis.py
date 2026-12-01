import os
import glob
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import scipy.spatial.distance as distance
import warnings

warnings.filterwarnings("ignore")

NUM_CLASSES = 3
CLASS_NAMES = ["Normal", "Non-COVID Pneumonia", "COVID-19"]
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_LIST = ["resnet50", "densenet121", "efficientnet_b3", "vgg16", "vit_b_16"]


def get_model(model_name, num_classes=NUM_CLASSES):
    if model_name == "resnet50":
        m = models.resnet50()
        m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, num_classes))
    elif model_name == "densenet121":
        m = models.densenet121()
        m.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(m.classifier.in_features, num_classes)
        )
    elif model_name == "efficientnet_b3":
        m = models.efficientnet_b3()
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif model_name == "vgg16":
        m = models.vgg16()
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
    elif model_name == "vit_b_16":
        m = models.vit_b_16()
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    return m


def create_expert_mask(shape=(224, 224)):
    mask = np.zeros(shape, dtype=np.float32)
    h, w = shape
    mask[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)] = 1.0
    return mask


def compute_iou(saliency_map, expert_mask, threshold=0.5):
    binary_cam = (saliency_map > threshold * saliency_map.max()).astype(np.uint8)
    binary_expert = (expert_mask > 0.5).astype(np.uint8)
    intersection = np.logical_and(binary_cam, binary_expert).sum()
    union = np.logical_or(binary_cam, binary_expert).sum()
    return float(intersection) / float(union) if union > 0 else 0.0


def compute_jsd(saliency_map, expert_mask):
    p = saliency_map.flatten() + 1e-10
    q = expert_mask.flatten() + 1e-10
    p /= p.sum()
    q /= q.sum()
    return distance.jensenshannon(p, q) ** 2


try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
except ImportError:
    print("Warning: pytorch-grad-cam not installed.")

try:
    from lime import lime_image
    from skimage.segmentation import mark_boundaries
except ImportError:
    print("Warning: LIME not installed.")

try:
    import shap
except ImportError:
    print("Warning: SHAP not installed.")


def vit_reshape_transform(tensor, height=14, width=14):
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    return result.permute(0, 3, 1, 2)


def get_gradcam_layer(model, model_name):
    if model_name == "resnet50":
        return [model.layer4[-1]]
    elif model_name == "densenet121":
        return [model.features.denseblock4]
    elif model_name == "efficientnet_b3":
        return [model.features[-1]]
    elif model_name == "vgg16":
        return [model.features[-1]]
    elif model_name == "vit_b_16":
        return [model.encoder.layers[-1].ln_1]
    return None


def generate_comprehensive_xai_plots(models_dir, split_dir, results_dir):
    print("\\nGenerating Comprehensive XAI Visualizations...")

    covid_test_dir = os.path.join(split_dir, "D3_COVID_19")
    sample_img_paths = (
        sorted(glob.glob(os.path.join(covid_test_dir, "*.png")))[:3]
        if os.path.exists(covid_test_dir)
        else []
    )

    if not sample_img_paths:
        print("[WARN] No COVID test images found for XAI.")
        return

    img_path = sample_img_paths[0]
    print(f"Using XAI sample: {os.path.basename(img_path)}")

    val_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    img_pil = Image.open(img_path).convert("RGB")
    input_t = val_transform(img_pil).unsqueeze(0).to(DEVICE)
    rgb_img = cv2.resize(np.array(img_pil, dtype=np.float32) / 255.0, (224, 224))
    expert_mask = create_expert_mask()

    # --- 19_gradcam_all_models.png ---
    print("Generating Grad-CAM for all models...")
    fig, axes = plt.subplots(2, 5, figsize=(22, 9))
    fig.suptitle(
        "Grad-CAM Saliency Maps — All 5 Architectures", fontsize=14, fontweight="bold"
    )
    axes[0][0].imshow(rgb_img)
    axes[0][0].set_title("Original Image", fontsize=9)
    for ax in axes[0][1:]:
        ax.set_visible(False)

    for col_idx, m_name in enumerate(MODEL_LIST):
        model_path = os.path.join(models_dir, f"{m_name}_best.pth")
        if not os.path.exists(model_path):
            continue
        model = get_model(m_name).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()

        target_layers = get_gradcam_layer(model, m_name)
        gradcam_vis = rgb_img
        iou_v = jsd_v = 0.0

        try:
            rt = vit_reshape_transform if m_name == "vit_b_16" else None
            cam = GradCAM(
                model=model, target_layers=target_layers, reshape_transform=rt
            )
            gray_cam = cam(input_tensor=input_t)[0, :]
            gradcam_vis = show_cam_on_image(rgb_img, gray_cam, use_rgb=True)
            iou_v = compute_iou(gray_cam, expert_mask)
            jsd_v = compute_jsd(gray_cam, expert_mask)
        except Exception as e:
            print(f"  GradCAM {m_name} error: {e}")

        ax = axes[1][col_idx]
        ax.imshow(gradcam_vis)
        ax.set_title(f"{m_name}\\nIoU={iou_v:.3f} | JSD={jsd_v:.3f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes[0]:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[1][0].set_xticks([])
    axes[1][0].set_yticks([])
    plt.tight_layout()
    plt.savefig(
        os.path.join(results_dir, "19_gradcam_all_models.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # --- 20_lime_analysis.png ---
    print("Generating LIME for top 2 models...")
    top2_models = ["resnet50", "densenet121"]
    fig, axes = plt.subplots(len(top2_models), 4, figsize=(18, 4 * len(top2_models)))
    fig.suptitle(
        "LIME Explanation — Feature Importance Superpixels",
        fontsize=13,
        fontweight="bold",
    )

    for row_idx, m_name in enumerate(top2_models):
        model_path = os.path.join(models_dir, f"{m_name}_best.pth")
        if not os.path.exists(model_path):
            continue
        model = get_model(m_name).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()

        def batch_predict(images):
            model.eval()
            batch = torch.stack(
                [
                    val_transform(Image.fromarray((i * 255).astype(np.uint8)))
                    for i in images
                ]
            ).to(DEVICE)
            with torch.no_grad():
                return F.softmax(model(batch), dim=1).cpu().numpy()

        try:
            explainer = lime_image.LimeImageExplainer()
            exp = explainer.explain_instance(
                rgb_img.astype("double"),
                batch_predict,
                top_labels=1,
                hide_color=0,
                num_samples=100,
            )
            top_label = exp.top_labels[0]

            temp_pos, mask_pos = exp.get_image_and_mask(
                top_label, positive_only=True, num_features=8, hide_rest=False
            )
            temp_neg, mask_neg = exp.get_image_and_mask(
                top_label, positive_only=False, num_features=8, hide_rest=False
            )

            iou_v = compute_iou(mask_pos.astype(np.float32), expert_mask)
            jsd_v = compute_jsd(mask_pos.astype(np.float32), expert_mask)

            ax0 = axes[row_idx][0] if len(top2_models) > 1 else axes[0]
            ax1 = axes[row_idx][1] if len(top2_models) > 1 else axes[1]
            ax2 = axes[row_idx][2] if len(top2_models) > 1 else axes[2]
            ax3 = axes[row_idx][3] if len(top2_models) > 1 else axes[3]

            ax0.imshow(rgb_img)
            ax0.set_title(f"{m_name}\\nOriginal", fontsize=8)
            ax1.imshow(mark_boundaries(temp_pos, mask_pos))
            ax1.set_title("LIME Positive", fontsize=8)
            ax2.imshow(mark_boundaries(temp_neg, mask_neg))
            ax2.set_title("LIME Neg+Pos", fontsize=8)

            heatmap = exp.segments.copy().astype(np.float32)
            for k, v in exp.local_exp[top_label]:
                heatmap[exp.segments == k] = v
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
            ax3.imshow(heatmap, cmap="coolwarm")
            ax3.set_title(f"LIME Heatmap\\nIoU={iou_v:.3f} JSD={jsd_v:.3f}", fontsize=8)

        except Exception as e:
            print(f"  LIME {m_name} error: {e}")

    for ax_row in axes:
        for ax in ax_row if len(top2_models) > 1 else axes:
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(
        os.path.join(results_dir, "20_lime_analysis.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()

    # --- 21_shap_all_models.png ---
    print("Generating SHAP for all models...")
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle(
        "SHAP DeepExplainer — Local Feature Importance", fontsize=14, fontweight="bold"
    )
    axes[0][0].imshow(rgb_img)
    axes[0][0].set_title("Original Image", fontsize=9)
    for ax in axes[0][1:]:
        ax.set_visible(False)

    for col_idx, m_name in enumerate(MODEL_LIST):
        model_path = os.path.join(models_dir, f"{m_name}_best.pth")
        if not os.path.exists(model_path):
            continue
        model = get_model(m_name).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()

        shap_vis = rgb_img
        iou_v = jsd_v = 0.0

        try:
            background = input_t.cpu().mean(dim=0, keepdim=True).to(DEVICE)
            e = shap.GradientExplainer(model, background)
            shap_values, _ = e.shap_values(input_t)

            if isinstance(shap_values, list) and len(shap_values) > 0:
                # Handle varying shap_values shapes correctly depending on PyTorch output
                shap_map = np.abs(shap_values[0][0].sum(axis=0))
            else:
                shap_map = np.abs(shap_values[0].sum(axis=0))

            shap_map = (shap_map - shap_map.min()) / (
                shap_map.max() - shap_map.min() + 1e-8
            )
            shap_vis = show_cam_on_image(rgb_img, shap_map, use_rgb=True)
            iou_v = compute_iou(shap_map, expert_mask)
            jsd_v = compute_jsd(shap_map, expert_mask)
        except Exception as e:
            print(f"  SHAP {m_name} error: {e}")

        ax = axes[1][col_idx]
        ax.imshow(shap_vis)
        ax.set_title(f"{m_name}\\nIoU={iou_v:.3f} | JSD={jsd_v:.3f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes[0]:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[1][0].set_xticks([])
    axes[1][0].set_yticks([])
    plt.tight_layout()
    plt.savefig(
        os.path.join(results_dir, "21_shap_all_models.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    print("[SUCCESS] Plots 19 to 21 generated.")


if __name__ == "__main__":
    MODELS_DIR = r"D:\UPJ\JURNAL SINTA (BARU)\script\output\models"
    SPLIT_DIR = r"D:\UPJ\JURNAL SINTA (BARU)\script\output\v4_split\test"
    RESULTS_DIR = r"D:\UPJ\JURNAL SINTA (BARU)\script\output\results"

    os.makedirs(RESULTS_DIR, exist_ok=True)
    generate_comprehensive_xai_plots(MODELS_DIR, SPLIT_DIR, RESULTS_DIR)
