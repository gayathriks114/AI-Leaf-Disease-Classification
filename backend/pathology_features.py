"""Interpretable leaf segmentation, pathology feature extraction, and diagnostic overlay (NumPy + Pillow)."""

from __future__ import annotations

import base64
import io
from collections import deque
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter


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


def _binary_dilation(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = mask.astype(bool, copy=True)
    for _ in range(iterations):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
            | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
            | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
        )
    return out


def _binary_erosion(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = mask.astype(bool, copy=True)
    for _ in range(iterations):
        p = np.pad(out, 1, mode="constant", constant_values=False)
        out = (
            p[:-2, :-2] & p[:-2, 1:-1] & p[:-2, 2:]
            & p[1:-1, :-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
            & p[2:, :-2] & p[2:, 1:-1] & p[2:, 2:]
        )
    return out


def _binary_closing_5x5(mask: np.ndarray) -> np.ndarray:
    img = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8), mode="L")
    closed = img.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    return np.asarray(closed, dtype=np.uint8) > 127


def _binary_opening_2x2(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask.astype(bool), ((0, 1), (0, 1)), mode="constant", constant_values=False)
    eroded = p[:-1, :-1] & p[:-1, 1:] & p[1:, :-1] & p[1:, 1:]
    p2 = np.pad(eroded, ((1, 0), (1, 0)), mode="constant", constant_values=False)
    return p2[:-1, :-1] | p2[:-1, 1:] | p2[1:, :-1] | p2[1:, 1:]


def _binary_fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill interior False holes surrounded by True pixels (4-connected border flood fill)."""
    h, w = mask.shape
    grid = mask.tolist()
    outside = [[False] * w for _ in range(h)]
    q: deque[Tuple[int, int]] = deque()

    for x in range(w):
        if not grid[0][x]:
            outside[0][x] = True
            q.append((0, x))
        if not grid[h - 1][x] and not outside[h - 1][x]:
            outside[h - 1][x] = True
            q.append((h - 1, x))
    for y in range(h):
        if not grid[y][0] and not outside[y][0]:
            outside[y][0] = True
            q.append((y, 0))
        if not grid[y][w - 1] and not outside[y][w - 1]:
            outside[y][w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not grid[ny][nx] and not outside[ny][nx]:
                outside[ny][nx] = True
                q.append((ny, nx))

    return ~np.asarray(outside, dtype=bool)


def _label_components(mask: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """Label 4-connected True regions and return (labels_array, component_sizes)."""
    h, w = mask.shape
    grid = mask.tolist()
    labels = [[0] * w for _ in range(h)]
    sizes: List[int] = []
    cur_label = 0

    for y in range(h):
        row = grid[y]
        lrow = labels[y]
        for x in range(w):
            if row[x] and lrow[x] == 0:
                cur_label += 1
                lrow[x] = cur_label
                q: deque[Tuple[int, int]] = deque([(y, x)])
                sz = 0
                while q:
                    cy, cx = q.popleft()
                    sz += 1
                    if cy > 0 and grid[cy - 1][cx] and labels[cy - 1][cx] == 0:
                        labels[cy - 1][cx] = cur_label
                        q.append((cy - 1, cx))
                    if cy + 1 < h and grid[cy + 1][cx] and labels[cy + 1][cx] == 0:
                        labels[cy + 1][cx] = cur_label
                        q.append((cy + 1, cx))
                    if cx > 0 and grid[cy][cx - 1] and labels[cy][cx - 1] == 0:
                        labels[cy][cx - 1] = cur_label
                        q.append((cy, cx - 1))
                    if cx + 1 < w and grid[cy][cx + 1] and labels[cy][cx + 1] == 0:
                        labels[cy][cx + 1] = cur_label
                        q.append((cy, cx + 1))
                sizes.append(sz)

    return np.asarray(labels, dtype=np.int32), sizes


def _sobel_grad_mag(gray: np.ndarray) -> np.ndarray:
    p = np.pad(gray, 1, mode="reflect")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    return np.hypot(gx, gy)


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

    h[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0)
    h[mask_g] = 60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0)
    h[mask_b] = 60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0)

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return h, s, v


def segment_leaf_mask(rgb_norm: np.ndarray) -> np.ndarray:
    """Segment the leaf blade from studio or natural backgrounds, retaining interior lesions."""
    r, g, b = rgb_norm[..., 0], rgb_norm[..., 1], rgb_norm[..., 2]
    h, s, v = _rgb_to_hsv_np(rgb_norm)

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

    bg_std = float(np.mean(np.std(border, axis=0)))
    if bg_std < 0.12:
        fg_candidate = foliage_seed | ((bg_dist > 0.14) & (v < 0.92))
    else:
        fg_candidate = foliage_seed

    fg_candidate = _binary_closing_5x5(fg_candidate)
    fg_candidate = _binary_fill_holes(fg_candidate)

    labeled, sizes = _label_components(fg_candidate)
    if sizes:
        max_size = float(max(sizes))
        keep = [idx + 1 for idx, sz in enumerate(sizes) if sz >= max(32.0, 0.18 * max_size)]
        mask = np.isin(labeled, keep)
    else:
        mask = np.zeros(rgb_norm.shape[:2], dtype=bool)

    if np.mean(mask) < 0.04:
        mask = np.ones(rgb_norm.shape[:2], dtype=bool)

    return _binary_fill_holes(mask)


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
    lesion_clean = _binary_opening_2x2(lesion_mask)
    _, comp_sizes = _label_components(lesion_mask)
    small_spots = 0
    large_lesion_pixels = 0
    total_lesion_pixels = max(int(np.sum(lesion_mask)), 1)

    for comp_sz in comp_sizes:
        if 2 <= comp_sz <= 28:
            small_spots += 1
        elif comp_sz >= 75:
            large_lesion_pixels += comp_sz

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    grad_mag = _sobel_grad_mag(gray)
    lesion_dilated = _binary_dilation(lesion_mask, iterations=2) & leaf_mask
    if np.any(lesion_dilated):
        ring_gradient_score = float(np.mean(grad_mag[lesion_dilated]))
    else:
        ring_gradient_score = 0.0

    leaf_eroded = _binary_erosion(leaf_mask, iterations=5)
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

    bg = ~leaf_mask
    canvas[bg] = canvas[bg] * 0.45

    ym = yellow_mask & ~lesion_mask
    canvas[ym] = canvas[ym] * 0.55 + np.array([250.0, 204.0, 21.0]) * 0.45

    lm = lesion_mask
    canvas[lm] = canvas[lm] * 0.42 + np.array([239.0, 68.0, 68.0]) * 0.58

    eroded = _binary_erosion(leaf_mask, iterations=1)
    boundary = leaf_mask & ~eroded
    canvas[boundary] = np.array([34.0, 197.0, 94.0])

    out_img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    out_img = out_img.resize((320, 320), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
