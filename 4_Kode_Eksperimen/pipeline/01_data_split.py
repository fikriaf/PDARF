import os
import glob
import shutil
import random
import numpy as np
import cv2
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split


def extract_radiomic_features(image_path, bins=16):
    """
    Extract radiomic features from image for K-means clustering.
    Based on Bhosale et al. (2023) - pixel intensity histogram + statistics.
    """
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
        np.percentile(img, 25),
        np.percentile(img, 75),
    ]

    return np.concatenate([hist, np.array(stats)])


def one_sample_per_patient(image_paths):
    """
    Weng et al. (2023): One sample per patient to avoid over-representation.
    Prevents multiple images from same patient inflating training set.
    """
    seen = {}
    selected = []

    for path in image_paths:
        fname = os.path.basename(path)
        try:
            pid = int("".join(c for c in fname.split("_")[0] if c.isdigit()))
        except:
            pid = hash(fname) % 1000000

        if pid not in seen:
            seen[pid] = path
            selected.append(path)

    return selected


def kmeans_balanced_sampling(
    image_paths, n_clusters=5, samples_per_cluster=20, random_seed=42
):
    """
    Bhosale et al. (2023): K-means based balanced sampling.
    Cluster images by radiomic features, then sample balanced from each cluster.
    This ensures representative sampling across different image characteristics.
    """
    random.seed(random_seed)
    np.random.seed(random_seed)

    features = []
    valid_paths = []

    for path in image_paths:
        feat = extract_radiomic_features(path)
        if feat is not None:
            features.append(feat)
            valid_paths.append(path)

    if len(features) < n_clusters:
        print(f"  Warning: Only {len(features)} images, returning all")
        return valid_paths

    features = np.array(features)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_seed, n_init=10)
    labels = kmeans.fit_predict(features)

    selected = []
    for cluster_id in range(n_clusters):
        cluster_indices = np.where(labels == cluster_id)[0]

        if len(cluster_indices) <= samples_per_cluster:
            selected.extend([valid_paths[i] for i in cluster_indices])
        else:
            chosen = random.sample(list(cluster_indices), samples_per_cluster)
            selected.extend([valid_paths[i] for i in chosen])

    return selected


def stratified_domain_preparation_v4(src_dir, dest_dir, random_seed=42):
    """
    v4 Methodology: K-means balanced sampling + one sample per patient.
    Based on recent research:
    - Bhosale et al. (2023): K-means clustering on radiomic features
    - Weng et al. (2023): One sample per patient principle

    Extracts exactly 1000 images per domain (700 train, 150 val, 150 test).
    """
    random.seed(random_seed)
    np.random.seed(random_seed)

    domains = {
        "D1_Normal": {"classes": ["Normal"], "total_samples": 1000},
        "D2_Non_COVID_Pneumonia": {
            "classes": ["Viral Pneumonia", "Lung Opacity"],
            "total_samples": 1000,
        },
        "D3_COVID_19": {"classes": ["COVID"], "total_samples": 1000},
    }

    print(f"--- v4 Methodology: K-means Balanced Sampling (Seed: {random_seed}) ---")
    print("References: Bhosale et al. (2023), Weng et al. (2023)")

    stats = []

    for domain_name, config in domains.items():
        print(f"\nProcessing {domain_name}...")
        domain_images = []
        samples_per_class = config["total_samples"] // len(config["classes"])

        for cls in config["classes"]:
            cls_dir = os.path.join(src_dir, cls)
            if not os.path.isdir(cls_dir):
                cls_dir = os.path.join(src_dir, cls.replace(" ", "_"))
                if not os.path.isdir(cls_dir):
                    print(f"  Warning: Class directory not found: {cls}")
                    continue

            images = glob.glob(os.path.join(cls_dir, "*.png")) + glob.glob(
                os.path.join(cls_dir, "*/*.png")
            )

            if len(images) == 0:
                print(f"  Warning: No images found for {cls}")
                continue

            print(f"  {cls}: Found {len(images)} images")

            # Step 1: One sample per patient (Weng et al. 2023)
            images = one_sample_per_patient(images)
            print(f"    After one-sample-per-patient: {len(images)} images")

            # Step 2: K-means balanced sampling (Bhosale et al. 2023)
            if len(images) > samples_per_class:
                images = kmeans_balanced_sampling(
                    images,
                    n_clusters=5,
                    samples_per_cluster=samples_per_cluster // 5,
                    random_seed=random_seed,
                )
                print(f"    After K-means balanced sampling: {len(images)} images")

            domain_images.extend(images[:samples_per_class])

        print(f"  {domain_name}: Total {len(domain_images)} images")

        # Split 70:15:15
        train_i, vt_i = train_test_split(
            domain_images, test_size=0.30, random_state=random_seed
        )
        val_i, test_i = train_test_split(vt_i, test_size=0.50, random_state=random_seed)

        splits = {"train": train_i, "val": val_i, "test": test_i}

        for split_name, file_list in splits.items():
            split_dir = os.path.join(dest_dir, split_name, domain_name)
            os.makedirs(split_dir, exist_ok=True)
            for file_path in file_list:
                shutil.copy2(
                    file_path, os.path.join(split_dir, os.path.basename(file_path))
                )

        stats.append(
            {
                "Domain": domain_name,
                "Total": len(domain_images),
                "Train": len(train_i),
                "Val": len(val_i),
                "Test": len(test_i),
            }
        )

        print(f"  -> Train: {len(train_i)}, Val: {len(val_i)}, Test: {len(test_i)}")

    print(f"\n[SUCCESS] v4 Dataset generated and split (70:15:15) at: {dest_dir}")
    print("D4 (MIDRC) should be processed/evaluated separately as the Target Domain.")

    return stats


if __name__ == "__main__":
    SOURCE_DIRECTORY = r"D:\UPJ\JURNAL SINTA (BARU)\COVID-19_Radiography_Dataset"
    OUTPUT_DIRECTORY = r"D:\UPJ\JURNAL SINTA (BARU)\script\output\v4_split"

    if os.path.exists(SOURCE_DIRECTORY):
        stratified_domain_preparation_v4(SOURCE_DIRECTORY, OUTPUT_DIRECTORY)
    else:
        print(f"Folder {SOURCE_DIRECTORY} not found!")
