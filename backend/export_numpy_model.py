"""Export trained PyTorch PlantDiseaseNet weights into a compact, zero-PyTorch NumPy .npz bundle."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch

from backend.model import DEFAULT_MODEL_PATH
from backend.pathology_features import FEATURE_NAMES
from backend.torch_net import PlantDiseaseNet


DEFAULT_NPZ_PATH = DEFAULT_MODEL_PATH.with_suffix(".npz")


def _fold_conv_bn(
    conv_w: np.ndarray,
    bn_w: np.ndarray,
    bn_b: np.ndarray,
    bn_mean: np.ndarray,
    bn_var: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm2d parameters directly into Conv2d weights and biases."""
    scale = bn_w / np.sqrt(bn_var + eps)
    folded_w = conv_w * scale[:, None, None, None]
    folded_b = bn_b - bn_mean * scale
    return folded_w.astype(np.float32), folded_b.astype(np.float32)


def _fold_linear_bn(
    lin_w: np.ndarray,
    lin_b: np.ndarray,
    bn_w: np.ndarray,
    bn_b: np.ndarray,
    bn_mean: np.ndarray,
    bn_var: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm1d parameters directly into Linear weights and biases."""
    scale = bn_w / np.sqrt(bn_var + eps)
    folded_w = lin_w * scale[:, None]
    folded_b = (lin_b - bn_mean) * scale + bn_b
    return folded_w.astype(np.float32), folded_b.astype(np.float32)


def export_pth_to_npz(
    pth_path: Path = DEFAULT_MODEL_PATH,
    npz_path: Path = DEFAULT_NPZ_PATH,
) -> Path:
    """Convert .pth checkpoint to folded float32 NumPy archive."""
    ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    sd: Dict[str, torch.Tensor] = ckpt["model_state_dict"]
    np_sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in sd.items()}

    arrays: Dict[str, np.ndarray] = {
        "class_names": np.array(ckpt["class_names"]),
        "feature_names": np.array(ckpt.get("feature_names", FEATURE_NAMES)),
        "feature_mean": np.array(ckpt["feature_mean"], dtype=np.float32),
        "feature_std": np.array(ckpt["feature_std"], dtype=np.float32),
    }

    # Fold 4 ConvBlocks (each has conv1 @ idx 0, bn1 @ idx 1, conv2 @ idx 3, bn2 @ idx 4)
    for b_idx in range(4):
        for c_num, (c_i, bn_i) in enumerate([(0, 1), (3, 4)], start=1):
            cw, cb = _fold_conv_bn(
                np_sd[f"cnn_backbone.{b_idx}.block.{c_i}.weight"],
                np_sd[f"cnn_backbone.{b_idx}.block.{bn_i}.weight"],
                np_sd[f"cnn_backbone.{b_idx}.block.{bn_i}.bias"],
                np_sd[f"cnn_backbone.{b_idx}.block.{bn_i}.running_mean"],
                np_sd[f"cnn_backbone.{b_idx}.block.{bn_i}.running_var"],
            )
            arrays[f"b{b_idx}_c{c_num}_w"] = cw
            arrays[f"b{b_idx}_c{c_num}_b"] = cb

    # Fold pathology MLP Linear(0) + BatchNorm1d(1)
    pw, pb = _fold_linear_bn(
        np_sd["pathology_mlp.0.weight"],
        np_sd["pathology_mlp.0.bias"],
        np_sd["pathology_mlp.1.weight"],
        np_sd["pathology_mlp.1.bias"],
        np_sd["pathology_mlp.1.running_mean"],
        np_sd["pathology_mlp.1.running_var"],
    )
    arrays["path_w"] = pw
    arrays["path_b"] = pb

    # Classifier Linear(0) -> ReLU -> Dropout -> Linear(3)
    arrays["cls0_w"] = np_sd["classifier.0.weight"]
    arrays["cls0_b"] = np_sd["classifier.0.bias"]
    arrays["cls3_w"] = np_sd["classifier.3.weight"]
    arrays["cls3_b"] = np_sd["classifier.3.bias"]

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **arrays)
    return npz_path


if __name__ == "__main__":
    out = export_pth_to_npz()
    print(f"Exported NumPy model to {out} ({out.stat().st_size} bytes)")
