"""Interpretable leaf segmentation, pathology feature extraction, and diagnostic overlay."""

from __future__ import annotations

import base64
import io
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage


FEATURE_NAMES = [
    "leaf_coverage",
    "excess_green_index",
    "healthy_green_ratio",
    "yellow_chlorosis_ratio",
    "dark_necrosis_ratio",
    "water_soaked_ratio",
    "small_spot_density",
    "large_lesion_ratio",
    "ring_gradient_score",
    "margin_lesion_ratio",
    "mean_saturation",
    "color_heterogeneity",
]


def _rgb_to_hsv_np(rgb_norm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0, 1] -> HSV (H in [0, 360), S in [0, 1], V in [0, 1])."""
    r, g, b = rgb_norm[..., 0], rgb_norm[..., 1], rgb_norm[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nonzero = delta > 1e-6

    mask_r = nonzero & (cmax == r)
    mask_g = nonzero & (cmax == g)
    mask_b = nonzero & (cmax == b)

    h[mask_r] = (60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0))
    h[mask_g] = (60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0))
    h[mask_b] = (60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0))

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return h, s, v


def segment_leaf_mask(rgb_norm: np.ndarray) -> np.ndarray:
    """Segment the leaf blade from studio or natural backgrounds, retaining interior lesions."""
    r, g, b = rgb_norm[..., 0], rgb_norm[..., 1], rgb_norm[..., 2]
    h, s, v = _rgb_to_hsv_np(rgb_norm)

    # Estimate border background color from outer 6-pixel frame
    border = np.concatenate(
        [
            rgb_norm[:6, :, :].reshape(-1, 3),
            rgb_norm[-6:, :, :].reshape(-1, 3),
            rgb_norm[:, :6, :].reshape(-1, 3),
            rgb_norm[:, -6:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border, axis=0)
    bg_dist = np.linalg.norm(rgb_norm - bg_median[None, None, :], axis=-1)

    exg = 2.0 * g - r - b
    plant_hue = (h >= 22.0) & (h <= 165.0) & (s >= 0.10) & (v >= 0.06)
    foliage_seed = (exg > 0.03) | (plant_hue & (bg_dist > 0.08))

    # If studio uniform background, also include darker interior/margin leaf pixels differing from bg
    bg_std = float(np.mean(np.std(border, axis=0)))
    if bg_std < 0.12:
        fg_candidate = foliage_seed | ((bg_dist > 0.14) & (v < 0.92))
    else:
        fg_candidate = foliage_seed

    # Keep largest connected leaf components and fill interior lesion holes
    fg_candidate = ndimage.binary_closing(fg_candidate, structure=np.ones((5, 5)))
    fg_candidate = ndimage.binary_fill_holes(fg_candidate)

    labeled, num_features = ndimage.label(fg_candidate)
    if num_features > 0:
        sizes = ndimage.sum(fg_candidate, labeled, range(1, num_features + 1))
        max_size = float(np.max(sizes))
        keep = [idx + 1 for idx, sz in enumerate(sizes) if sz >= max(32.0, 0.18 * max_size)]
        mask = np.isin(labeled, keep)
    else:
        mask = np.zeros(rgb_norm.shape[:2], dtype=bool)

    # Fallback if image is zoomed tightly onto a leaf surface with no background
    if np.mean(mask) < 0.04:
        mask = np.ones(rgb_norm.shape[:2], dtype=bool)

    return ndimage.binary_fill_holes(mask)


def extract_pathology_analysis(image: Image.Image, size: int = 128) -> Dict:
    """Compute pathology feature vector, human metrics, and diagnostic masks."""
    rgb_img = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    rgb_u8 = np.asarray(rgb_img, dtype=np.uint8)
    rgb = rgb_u8.astype(np.float32) / 255.0

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h, s, v = _rgb_to_hsv_np(rgb)
    exg = 2.0 * g - r - b

    leaf_mask = segment_leaf_mask(rgb)
    leaf_area = max(int(np.sum(leaf_mask)), 1)

    # Foliar tissue zones within the leaf mask
    healthy_green_mask = leaf_mask & (h >= 68.0) & (h <= 158.0) & (s >= 0.18) & (v >= 0.18) & (exg > 0.06)
    yellow_chlorosis_mask = leaf_mask & (
        ((h >= 34.0) & (h < 68.0) & (s >= 0.22) & (v >= 0.30))
        | ((r > g * 0.88) & (g > b * 1.25) & (v > 0.40) & (exg <= 0.08))
    )
    dark_necrosis_mask = leaf_mask & (
        ((v < 0.28) & (exg < 0.05))
        | ((h < 38.0) & (s >= 0.16) & (v >= 0.05) & (v < 0.45) & (r >= g * 0.92))
    )
    water_soaked_mask = (
        leaf_mask
        & ~healthy_green_mask
        & ~yellow_chlorosis_mask
        & ~dark_necrosis_mask
        & (v < 0.56)
        & (s < 0.42)
        & (exg < 0.07)
    )

    lesion_mask = dark_necrosis_mask | water_soaked_mask

    # Connected-component morphology on lesions
    lesion_clean = ndimage.binary_opening(lesion_mask, structure=np.ones((2, 2)))
    labeled_lesions, n_lesions = ndimage.label(lesion_mask)
    small_spots = 0
    large_lesion_pixels = 0
    total_lesion_pixels = max(int(np.sum(lesion_mask)), 1)

    if n_lesions > 0:
        comp_sizes = ndimage.sum(lesion_mask, labeled_lesions, range(1, n_lesions + 1))
        for comp_sz in comp_sizes:
            if 2.0 <= comp_sz <= 28.0:
                small_spots += 1
            elif comp_sz >= 75.0:
                large_lesion_pixels += int(comp_sz)

    # Edge / concentric ring gradient energy around lesions (high in target-ring Early Blight)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    grad_mag = np.hypot(gx, gy)
    lesion_dilated = ndimage.binary_dilation(lesion_mask, iterations=2) & leaf_mask
    if np.any(lesion_dilated):
        ring_gradient_score = float(np.mean(grad_mag[lesion_dilated]))
    else:
        ring_gradient_score = 0.0

    # Margin lesion ratio: lesions within 5 px of leaf boundary
    leaf_eroded = ndimage.binary_erosion(leaf_mask, iterations=5)
    margin_zone = leaf_mask & ~leaf_eroded
    margin_area = max(int(np.sum(margin_zone)), 1)
    margin_lesion_ratio = float(np.sum(lesion_mask & margin_zone)) / margin_area

    leaf_coverage = float(leaf_area) / float(size * size)
    excess_green_index = float(np.mean(exg[leaf_mask]))
    healthy_green_ratio = float(np.sum(healthy_green_mask)) / leaf_area
    yellow_chlorosis_ratio = float(np.sum(yellow_chlorosis_mask)) / leaf_area
    dark_necrosis_ratio = float(np.sum(dark_necrosis_mask)) / leaf_area
    water_soaked_ratio = float(np.sum(water_soaked_mask)) / leaf_area
    small_spot_density = min(float(small_spots) / max(leaf_coverage * 40.0, 1.0), 1.5)
    large_lesion_ratio = float(large_lesion_pixels) / total_lesion_pixels if np.sum(lesion_mask) > 10 else 0.0
    mean_saturation = float(np.mean(s[leaf_mask]))
    color_heterogeneity = float(np.mean(np.std(rgb[leaf_mask], axis=0)))

    feature_vector = np.array(
        [
            leaf_coverage,
            excess_green_index,
            healthy_green_ratio,
            yellow_chlorosis_ratio,
            dark_necrosis_ratio,
            water_soaked_ratio,
            small_spot_density,
            large_lesion_ratio,
            ring_gradient_score,
            margin_lesion_ratio,
            mean_saturation,
            color_heterogeneity,
        ],
        dtype=np.float32,
    )

    # Diagnostic overlay image (256x256 for crisp display)
    overlay_b64 = _render_diagnostic_overlay(
        rgb_u8=rgb_u8,
        leaf_mask=leaf_mask,
        yellow_mask=yellow_chlorosis_mask,
        lesion_mask=lesion_mask | lesion_clean,
    )

    metrics = {
        "leaf_coverage_pct": round(leaf_coverage * 100.0, 1),
        "healthy_green_pct": round(healthy_green_ratio * 100.0, 1),
        "chlorosis_yellow_pct": round(yellow_chlorosis_ratio * 100.0, 1),
        "necrosis_dark_pct": round(dark_necrosis_ratio * 100.0, 1),
        "water_soaked_pct": round(water_soaked_ratio * 100.0, 1),
        "excess_green_index": round(excess_green_index, 3),
        "small_spot_count": int(small_spots),
        "large_lesion_share_pct": round(large_lesion_ratio * 100.0, 1),
        "ring_gradient_score": round(ring_gradient_score, 3),
    }

    return {
        "features": feature_vector,
        "metrics": metrics,
        "overlay_png_base64": overlay_b64,
        "rgb_resized": rgb,
    }


def _render_diagnostic_overlay(
    rgb_u8: np.ndarray,
    leaf_mask: np.ndarray,
    yellow_mask: np.ndarray,
    lesion_mask: np.ndarray,
) -> str:
    """Create a visual pathology overlay PNG (base64 data URI) showing detected symptoms."""
    canvas = rgb_u8.astype(np.float32).copy()

    # Slightly dim background outside leaf for clarity
    bg = ~leaf_mask
    canvas[bg] = canvas[bg] * 0.45

    # Highlight yellow chlorosis / mold in warm amber
    ym = yellow_mask & ~lesion_mask
    canvas[ym] = canvas[ym] * 0.55 + np.array([250.0, 204.0, 21.0]) * 0.45

    # Highlight necrotic / water-soaked / bacterial lesions in crimson
    lm = lesion_mask
    canvas[lm] = canvas[lm] * 0.42 + np.array([239.0, 68.0, 68.0]) * 0.58

    # Draw leaf boundary in bright emerald
    eroded = ndimage.binary_erosion(leaf_mask, iterations=1)
    boundary = leaf_mask & ~eroded
    canvas[boundary] = np.array([34.0, 197.0, 94.0])

    out_img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    out_img = out_img.resize((320, 320), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
