import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import random

BATCH_SIZE = 32
EPOCHS = 35
NUM_CLASSES = 3
PATIENCE = 7
RANDOM_SEED = 42


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance in medical imaging.
    Based on Lin et al. (2017) - focuses on hard examples.
    """

    def __init__(self, alpha=1.0, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


def get_model(model_name, num_classes=NUM_CLASSES):
    """Returns pretrained model with modified classifier for medical imaging."""
    if model_name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        model.fc = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(model.fc.in_features, num_classes)
        )
    elif model_name == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(model.classifier.in_features, num_classes)
        )
    elif model_name == "efficientnet_b3":
        model = models.efficientnet_b3(
            weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1
        )
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif model_name == "vgg16":
        model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif model_name == "vit_b_16":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    else:
        raise ValueError(f"Model {model_name} not supported.")
    return model


def get_optimizer(model, model_name):
    """Get optimizer with model-specific learning rates."""
    if model_name == "vit_b_16":
        lr = 3e-5
        wd = 1e-4
    elif model_name == "resnet50":
        lr = 5e-5
        wd = 1e-5
    else:
        lr = 1e-4
        wd = 1e-5
    return optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


def train_model(
    model_name, train_loader, val_loader, device, output_dir, epochs=EPOCHS
):
    """
    Complete training pipeline with:
    - Focal Loss for class imbalance
    - Cosine Annealing LR scheduler
    - Early stopping with patience
    - Gradient clipping for stability
    """
    print(f"\n{'=' * 60}")
    print(f"  Training: {model_name.upper()}")
    print(f"{'=' * 60}")

    model = get_model(model_name).to(device)

    criterion = FocalLoss(alpha=1.0, gamma=2.0)
    optimizer = get_optimizer(model, model_name)

    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_no_improve = 0

    for epoch in range(epochs):
        # Warmup for ViT and ResNet (first 5 epochs)
        if model_name in ["vit_b_16", "resnet50"] and epoch < 5:
            warmup_lr = optimizer.param_groups[0]["lr"] * (epoch + 1) / 5
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr

        # TRAINING PHASE
        model.train()
        running_loss, corrects, total = 0.0, 0, 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            corrects += torch.sum(preds == labels.data)
            total += inputs.size(0)

        train_loss = running_loss / total
        train_acc = corrects.double() / total

        # VALIDATION PHASE
        model.eval()
        val_loss, val_corrects, val_total = 0.0, 0, 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_corrects += torch.sum(preds == labels.data)
                val_total += inputs.size(0)

        val_loss = val_loss / val_total
        val_acc = val_corrects.double() / val_total

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"  Ep {epoch + 1:02d}/{epochs} | Loss: {train_loss:.4f}/{val_loss:.4f} | Acc: {train_acc:.4f}/{val_acc:.4f} | LR: {current_lr:.1e}"
        )

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc.item())
        history["val_acc"].append(val_acc.item())
        history["lr"].append(current_lr)

        # EARLY STOPPING & CHECKPOINTING
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            epochs_no_improve = 0
            torch.save(
                model.state_dict(), os.path.join(output_dir, f"{model_name}_best.pth")
            )
            print(f"    -> New best! Val Acc: {val_acc:.4f}")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= PATIENCE:
            print(
                f"  Early stopping at epoch {epoch + 1}. Best Val Acc: {best_val_acc:.4f}"
            )
            break

    # Save training history
    df = pd.DataFrame(history)
    df.to_csv(
        os.path.join(output_dir, f"{model_name}_training_history.csv"), index=False
    )

    gap = abs(train_acc.item() - best_val_acc.item())
    print(
        f"[SUCCESS] {model_name} trained. Best Val Acc: {best_val_acc:.4f} | Train-Val Gap: {gap:.4f}"
    )

    return history


if __name__ == "__main__":
    seed_everything(RANDOM_SEED)

    out_dir = r"D:\UPJ\JURNAL SINTA (BARU)\script\output\models"
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Processing using device: {device}")

    # Use v4 split dataset
    dataset_dir = r"D:\UPJ\JURNAL SINTA (BARU)\script\output\v4_split"
    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "val")

    if not os.path.exists(train_dir):
        print(f"Training folder {train_dir} not found! Run 01_data_split.py first.")
        exit(1)

    # PRO-LEVEL MEDICAL DATA AUGMENTATION
    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomRotation(10),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)

    global NUM_CLASSES
    NUM_CLASSES = len(train_dataset.classes)

    print(
        f"Found {len(train_dataset)} training and {len(val_dataset)} validation images across {NUM_CLASSES} classes."
    )
    print(f"Class mapping: {train_dataset.class_to_idx}")

    # Class distribution check
    from collections import Counter

    train_labels = [label for _, label in train_dataset]
    class_dist = Counter(train_labels)
    print(f"Training class distribution: {class_dist}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # Benchmark all 5 architectures
    models_to_train = [
        "resnet50",
        "densenet121",
        "efficientnet_b3",
        "vgg16",
        "vit_b_16",
    ]

    print(f"\n{'=' * 60}")
    print("Starting Multi-Architecture Training")
    print(f"Models: {models_to_train}")
    print(f"{'=' * 60}")

    all_histories = {}
    for m in models_to_train:
        all_histories[m] = train_model(m, train_loader, val_loader, device, out_dir)

    print(f"\n{'=' * 60}")
    print("All models trained successfully!")
    print(f"{'=' * 60}")
