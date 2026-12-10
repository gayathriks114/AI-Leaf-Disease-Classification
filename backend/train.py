"""Training pipeline for PlantDiseaseNet (supports real PlantVillage folders & calibrated synthetic generator)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from scipy import ndimage
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from backend.disease_knowledge import CLASS_NAMES
from backend.model import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from backend.pathology_features import FEATURE_NAMES, extract_pathology_analysis
from backend.torch_net import PlantDiseaseNet

SAMPLES_DIR = Path(__file__).resolve().parent / "data" / "samples"

# Mapping from standard PlantVillage directory names to the 5 target classes
PLANTVILLAGE_FOLDER_MAP = {
    "healthy": "Healthy",
    "early_blight": "Early Blight",
    "late_blight": "Late Blight",
    "leaf_mold": "Leaf Mold",
    "bacterial_spot": "Bacterial Spot",
}


def map_folder_to_class(folder_name: str) -> str | None:
    """Map PlantVillage folder names like 'Tomato___Early_blight' to one of CLASS_NAMES."""
    normalized = folder_name.strip().lower().replace(" ", "_")
    for key, target in PLANTVILLAGE_FOLDER_MAP.items():
        if key in normalized:
            return target
    return None


def generate_leaf_image(class_name: str, rng: np.random.Generator, size: int = 128) -> Image.Image:
    """Synthesize a realistic PlantVillage-style leaf image with class-specific pathology."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = size * (0.5 + rng.uniform(-0.04, 0.04))
    cy = size * (0.52 + rng.uniform(-0.04, 0.04))
    angle = rng.uniform(-0.45, 0.45)

    dx = (xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle)
    dy = -(xx - cx) * np.sin(angle) + (yy - cy) * np.cos(angle)

    # Ovate leaf silhouette with pointed tip and subtle serrated edge
    scale_x = size * rng.uniform(0.24, 0.30)
    scale_y = size * rng.uniform(0.36, 0.42)
    norm_y = dy / scale_y  # -1 tip to +1 base
    taper = np.clip(1.0 - 0.38 * (-norm_y), 0.35, 1.25)
    serration = 0.04 * np.sin(norm_y * 18.0 + rng.uniform(0, 3.14))
    leaf_dist = ((dx / (scale_x * taper)) ** 2) + ((dy / scale_y) ** 2) + serration
    leaf_mask = leaf_dist <= 1.0

    # Add short petiole stem at bottom
    stem_mask = (np.abs(dx) < size * 0.022) & (dy > scale_y * 0.78) & (dy < scale_y * 1.12)
    leaf_mask = leaf_mask | stem_mask

    # Background (PlantVillage neutral light/grey or occasional soil/field bokeh)
    bg_type = rng.choice(["studio_light", "studio_grey", "natural_dark"], p=[0.45, 0.35, 0.20])
    if bg_type == "studio_light":
        base_bg = rng.uniform(0.76, 0.90)
        bg = np.stack([
            np.full((size, size), base_bg + rng.uniform(-0.03, 0.03)),
            np.full((size, size), base_bg + rng.uniform(-0.03, 0.03)),
            np.full((size, size), base_bg + rng.uniform(-0.03, 0.03)),
        ], axis=-1)
    elif bg_type == "studio_grey":
        base_bg = rng.uniform(0.48, 0.68)
        bg = np.full((size, size, 3), base_bg, dtype=np.float32)
    else:
        bg = np.stack([
            np.full((size, size), rng.uniform(0.18, 0.32)),
            np.full((size, size), rng.uniform(0.16, 0.28)),
            np.full((size, size), rng.uniform(0.12, 0.22)),
        ], axis=-1)

    bg_noise = ndimage.gaussian_filter(rng.normal(0, 0.035, (size, size)), sigma=2.5)
    bg = np.clip(bg + bg_noise[..., None], 0.0, 1.0)

    # Healthy base chlorophyll color + midrib + lateral veins
    g_base = rng.uniform(0.42, 0.64)
    r_base = g_base * rng.uniform(0.42, 0.62)
    b_base = g_base * rng.uniform(0.24, 0.44)

    leaf_rgb = np.zeros((size, size, 3), dtype=np.float32)
    leaf_rgb[..., 0] = r_base
    leaf_rgb[..., 1] = g_base
    leaf_rgb[..., 2] = b_base

    # Natural chlorophyll mottling
    mottle = ndimage.gaussian_filter(rng.normal(0, 0.055, (size, size)), sigma=size / 22.0)
    leaf_rgb[..., 0] += mottle * 0.5
    leaf_rgb[..., 1] += mottle
    leaf_rgb[..., 2] += mottle * 0.3

    # Midrib and angled lateral veins (lighter green)
    midrib = np.exp(-((dx / (size * 0.014)) ** 2)) * ((dy < scale_y * 1.05) & (dy > -scale_y * 0.92))
    vein_pattern = np.exp(-(((np.sin((dy - np.abs(dx) * 0.65) * 0.32)) ** 2) * 18.0)) * (np.abs(dx) > 2.0)
    vein_strength = np.clip(midrib * 0.14 + vein_pattern * 0.045, 0.0, 0.16)
    leaf_rgb[..., 0] += vein_strength * 0.7
    leaf_rgb[..., 1] += vein_strength * 0.9
    leaf_rgb[..., 2] += vein_strength * 0.4

    # Apply class-specific foliar disease morphology
    leaf_coords = np.argwhere(leaf_mask & (dy < scale_y * 0.85))
    if len(leaf_coords) > 20:
        if class_name == "Early Blight":
            # Concentric dark brown target rings with bright yellow chlorotic halos
            n_lesions = int(rng.integers(3, 9))
            chosen = leaf_coords[rng.choice(len(leaf_coords), size=n_lesions, replace=False)]
            for ly, lx in chosen:
                rad = rng.uniform(size * 0.055, size * 0.115)
                dist = np.hypot((yy - ly) * rng.uniform(0.85, 1.15), (xx - lx) * rng.uniform(0.85, 1.15))
                halo = (dist < rad * 1.48) & (dist >= rad * 0.88) & leaf_mask
                lesion = (dist < rad * 0.92) & leaf_mask
                rings = 0.5 + 0.5 * np.sin((dist / max(rad, 1.0)) * 18.0)

                leaf_rgb[halo, 0] = rng.uniform(0.76, 0.92)
                leaf_rgb[halo, 1] = rng.uniform(0.68, 0.84)
                leaf_rgb[halo, 2] = rng.uniform(0.14, 0.28)

                leaf_rgb[lesion, 0] = 0.24 + 0.14 * rings[lesion]
                leaf_rgb[lesion, 1] = 0.15 + 0.09 * rings[lesion]
                leaf_rgb[lesion, 2] = 0.09 + 0.05 * rings[lesion]

        elif class_name == "Late Blight":
            # Large irregular water-soaked dark olive/grey-brown blotches near edges/tips
            eroded = ndimage.binary_erosion(leaf_mask, iterations=max(2, size // 24))
            margin_coords = np.argwhere(leaf_mask & ~eroded)
            anchor_pool = margin_coords if len(margin_coords) > 10 else leaf_coords
            n_blotches = int(rng.integers(2, 5))
            chosen = anchor_pool[rng.choice(len(anchor_pool), size=n_blotches, replace=False)]
            blotch_field = np.zeros((size, size), dtype=np.float32)
            for ly, lx in chosen:
                rad_y = rng.uniform(size * 0.15, size * 0.28)
                rad_x = rng.uniform(size * 0.14, size * 0.26)
                warp = ndimage.gaussian_filter(rng.normal(0, 0.28, (size, size)), sigma=size / 14.0)
                dist = np.sqrt(((yy - ly) / rad_y) ** 2 + ((xx - lx) / rad_x) ** 2) + warp
                blotch_field = np.maximum(blotch_field, np.clip(1.0 - dist, 0.0, 1.0))

            water_soaked = (blotch_field > 0.12) & (blotch_field <= 0.38) & leaf_mask
            necrotic_core = (blotch_field > 0.38) & leaf_mask

            leaf_rgb[water_soaked, 0] = rng.uniform(0.28, 0.38)
            leaf_rgb[water_soaked, 1] = rng.uniform(0.32, 0.42)
            leaf_rgb[water_soaked, 2] = rng.uniform(0.24, 0.32)

            leaf_rgb[necrotic_core, 0] = rng.uniform(0.14, 0.24)
            leaf_rgb[necrotic_core, 1] = rng.uniform(0.13, 0.21)
            leaf_rgb[necrotic_core, 2] = rng.uniform(0.11, 0.18)

        elif class_name == "Leaf Mold":
            # Diffuse pale-yellow to bright-yellow chlorotic patches with soft olive mold centers
            n_patches = int(rng.integers(4, 10))
            chosen = leaf_coords[rng.choice(len(leaf_coords), size=n_patches, replace=False)]
            mold_field = np.zeros((size, size), dtype=np.float32)
            for ly, lx in chosen:
                rad = rng.uniform(size * 0.08, size * 0.16)
                warp = ndimage.gaussian_filter(rng.normal(0, 0.18, (size, size)), sigma=size / 16.0)
                dist = np.hypot(yy - ly, xx - lx) / rad + warp
                mold_field = np.maximum(mold_field, np.clip(1.0 - dist, 0.0, 1.0))

            yellow_zone = (mold_field > 0.18) & leaf_mask
            blend = np.clip((mold_field[yellow_zone] - 0.18) * 1.4, 0.0, 1.0)
            leaf_rgb[yellow_zone, 0] = leaf_rgb[yellow_zone, 0] * (1 - blend) + 0.88 * blend
            leaf_rgb[yellow_zone, 1] = leaf_rgb[yellow_zone, 1] * (1 - blend) + 0.82 * blend
            leaf_rgb[yellow_zone, 2] = leaf_rgb[yellow_zone, 2] * (1 - blend) + 0.18 * blend

            olive_center = (mold_field > 0.68) & leaf_mask
            leaf_rgb[olive_center, 0] = rng.uniform(0.44, 0.54)
            leaf_rgb[olive_center, 1] = rng.uniform(0.45, 0.55)
            leaf_rgb[olive_center, 2] = rng.uniform(0.18, 0.26)

        elif class_name == "Bacterial Spot":
            # Numerous small, scattered dark brown/black pinpoint specks with optional narrow halos
            n_specks = int(rng.integers(22, 52))
            chosen = leaf_coords[rng.choice(len(leaf_coords), size=min(n_specks, len(leaf_coords)), replace=False)]
            for ly, lx in chosen:
                rad = rng.uniform(max(1.2, size * 0.011), max(2.8, size * 0.025))
                dist = np.hypot(yy - ly, xx - lx)
                thin_halo = (dist < rad * 1.65) & (dist >= rad) & leaf_mask
                speck = (dist < rad) & leaf_mask

                if rng.random() < 0.55:
                    leaf_rgb[thin_halo, 0] = rng.uniform(0.68, 0.82)
                    leaf_rgb[thin_halo, 1] = rng.uniform(0.64, 0.78)
                    leaf_rgb[thin_halo, 2] = rng.uniform(0.18, 0.28)

                leaf_rgb[speck, 0] = rng.uniform(0.10, 0.20)
                leaf_rgb[speck, 1] = rng.uniform(0.07, 0.14)
                leaf_rgb[speck, 2] = rng.uniform(0.05, 0.11)

    # Combine leaf and background with gentle soft edge & slight lighting gradient
    light_grad = 1.0 + rng.uniform(-0.10, 0.10) * ((xx - cx) / size) + rng.uniform(-0.08, 0.08) * ((yy - cy) / size)
    leaf_alpha = ndimage.gaussian_filter(leaf_mask.astype(np.float32), sigma=0.7)
    composite = bg * (1.0 - leaf_alpha[..., None]) + leaf_rgb * leaf_alpha[..., None]
    composite = np.clip(composite * light_grad[..., None], 0.0, 1.0)

    img = Image.fromarray((composite * 255.0).astype(np.uint8), mode="RGB")
    if rng.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.2, 0.6))))
    return img


def build_synthetic_dataset(samples_per_class: int = 280, seed: int = 42) -> Tuple[List[Image.Image], List[int]]:
    """Build balanced synthetic dataset across all 5 Crop Health classes."""
    rng = np.random.default_rng(seed)
    images: List[Image.Image] = []
    labels: List[int] = []
    for idx, cname in enumerate(CLASS_NAMES):
        for _ in range(samples_per_class):
            images.append(generate_leaf_image(cname, rng, size=128))
            labels.append(idx)
    return images, labels


def load_real_plantvillage_dataset(data_dir: Path, max_per_class: int = 800) -> Tuple[List[Image.Image], List[int]]:
    """Load real PlantVillage images from folder structure."""
    images: List[Image.Image] = []
    labels: List[int] = []
    per_class_files: Dict[str, List[Path]] = {c: [] for c in CLASS_NAMES}

    for subdir in sorted(data_dir.iterdir()):
        if not subdir.is_dir():
            continue
        mapped = map_folder_to_class(subdir.name)
        if mapped is None:
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
            per_class_files[mapped].extend(subdir.glob(ext))

    rng = random.Random(42)
    for idx, cname in enumerate(CLASS_NAMES):
        files = per_class_files[cname]
        rng.shuffle(files)
        for fp in files[:max_per_class]:
            with Image.open(fp) as im:
                images.append(im.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR))
            labels.append(idx)

    if not images:
        raise ValueError(f"No matching PlantVillage class folders found inside {data_dir}")
    return images, labels


def generate_demo_samples(samples_dir: Path = SAMPLES_DIR, seed: int = 2026) -> List[Path]:
    """Generate crisp 256x256 sample images for each of the 5 classes for immediate UI testing."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    saved: List[Path] = []
    for cname in CLASS_NAMES:
        img = generate_leaf_image(cname, rng, size=256)
        slug = cname.lower().replace(" ", "_")
        out_path = samples_dir / f"{slug}.png"
        img.save(out_path, format="PNG")
        saved.append(out_path)
    return saved


def train_model(
    data_dir: Path | None = None,
    samples_per_class: int = 280,
    epochs: int = 16,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    model_out: Path = DEFAULT_MODEL_PATH,
    metadata_out: Path = DEFAULT_METADATA_PATH,
) -> Dict:
    """Train PlantDiseaseNet and save weights, feature stats, and evaluation metrics."""
    torch.manual_seed(42)
    np.random.seed(42)

    if data_dir is not None:
        source_mode = f"plantvillage:{data_dir}"
        images, labels = load_real_plantvillage_dataset(data_dir)
    else:
        source_mode = "calibrated_synthetic_plantvillage"
        images, labels = build_synthetic_dataset(samples_per_class=samples_per_class, seed=42)

    # Extract image tensors + pathology feature vectors
    img_tensors = []
    feat_vectors = []
    for img in images:
        analysis = extract_pathology_analysis(img, size=128)
        rgb = analysis["rgb_resized"]
        normed = (rgb - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]
        img_tensors.append(np.transpose(normed, (2, 0, 1)).astype(np.float32))
        feat_vectors.append(analysis["features"])

    x_img = np.stack(img_tensors, axis=0)
    x_feat = np.stack(feat_vectors, axis=0)
    y_arr = np.array(labels, dtype=np.int64)

    # Stratified 80/20 split
    perm = np.random.default_rng(42).permutation(len(y_arr))
    x_img, x_feat, y_arr = x_img[perm], x_feat[perm], y_arr[perm]
    split = int(0.8 * len(y_arr))

    x_img_tr, x_img_va = x_img[:split], x_img[split:]
    x_feat_tr, x_feat_va = x_feat[:split], x_feat[split:]
    y_tr, y_va = y_arr[:split], y_arr[split:]

    feat_mean = x_feat_tr.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(x_feat_tr.std(axis=0), 1e-4).astype(np.float32)

    x_feat_tr_n = (x_feat_tr - feat_mean) / feat_std
    x_feat_va_n = (x_feat_va - feat_mean) / feat_std

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_img_tr),
            torch.from_numpy(x_feat_tr_n),
            torch.from_numpy(y_tr),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_img_va),
            torch.from_numpy(x_feat_va_n),
            torch.from_numpy(y_va),
        ),
        batch_size=batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PlantDiseaseNet(num_classes=len(CLASS_NAMES), num_features=len(FEATURE_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for b_img, b_feat, b_y in train_loader:
            b_img, b_feat, b_y = b_img.to(device), b_feat.to(device), b_y.to(device)
            optimizer.zero_grad()
            logits = model(b_img, b_feat)
            loss = criterion(logits, b_y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * len(b_y)
        scheduler.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for b_img, b_feat, b_y in val_loader:
                b_img, b_feat, b_y = b_img.to(device), b_feat.to(device), b_y.to(device)
                preds = model(b_img, b_feat).argmax(dim=1)
                correct += int((preds == b_y).sum().item())
                total += len(b_y)

        val_acc = correct / max(total, 1)
        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch:02d}/{epochs} | train_loss={tr_loss / len(y_tr):.4f} | val_acc={val_acc * 100:.2f}%")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Final validation report
    all_preds: List[int] = []
    with torch.no_grad():
        for b_img, b_feat, _ in val_loader:
            preds = model(b_img.to(device), b_feat.to(device)).argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)

    cm = confusion_matrix(y_va, all_preds).tolist()
    report = classification_report(y_va, all_preds, target_names=CLASS_NAMES, output_dict=True)

    model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": list(CLASS_NAMES),
            "feature_names": list(FEATURE_NAMES),
            "feature_mean": feat_mean.tolist(),
            "feature_std": feat_std.tolist(),
        },
        model_out,
    )

    metadata = {
        "architecture": "PlantDiseaseNet (4-Block CNN + 12-Feature Pathology Fusion)",
        "classes": list(CLASS_NAMES),
        "dataset_source": source_mode,
        "total_samples": int(len(y_arr)),
        "train_samples": int(len(y_tr)),
        "val_samples": int(len(y_va)),
        "validation_accuracy_pct": round(best_acc * 100.0, 2),
        "confusion_matrix": cm,
        "per_class_f1": {
            cname: round(report[cname]["f1-score"] * 100.0, 2) for cname in CLASS_NAMES
        },
    }
    metadata_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    from backend.export_numpy_model import export_pth_to_npz

    export_pth_to_npz(model_out, model_out.with_suffix(".npz"))
    generate_demo_samples()
    print(f"Saved model to {model_out} (val_acc={metadata['validation_accuracy_pct']}%)")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PlantDiseaseNet on PlantVillage or synthetic data.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Path to PlantVillage class folders.")
    parser.add_argument("--samples-per-class", type=int, default=280, help="Synthetic samples per class.")
    parser.add_argument("--epochs", type=int, default=16, help="Training epochs.")
    args = parser.parse_args()
    train_model(data_dir=args.data_dir, samples_per_class=args.samples_per_class, epochs=args.epochs)


if __name__ == "__main__":
    main()
