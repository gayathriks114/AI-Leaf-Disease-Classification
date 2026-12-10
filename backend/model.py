"""Lightweight pure-NumPy PlantDiseaseNet inference engine (no PyTorch/SciPy required at runtime)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from backend.disease_knowledge import CLASS_NAMES, DISEASE_CATALOG
from backend.pathology_features import FEATURE_NAMES, extract_pathology_analysis
from backend.voice_engine import get_prebuilt_audio_urls
from backend.voice_localization import build_voice_payload


DEFAULT_NPZ_PATH = Path(__file__).resolve().parent / "models" / "plant_disease_net.npz"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "plant_disease_net.pth"
DEFAULT_METADATA_PATH = Path(__file__).resolve().parent / "models" / "model_metadata.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image_array(rgb_norm: np.ndarray) -> np.ndarray:
    """Normalize HxWx3 float32 RGB [0, 1] into 3xHxW float32 array."""
    normed = (rgb_norm - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]
    return np.transpose(normed, (2, 0, 1)).astype(np.float32)


def _conv2d_3x3_relu(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact Conv2d(padding=1) + folded BatchNorm + ReLU using im2col matmul."""
    c_in, h, w_in = x.shape
    c_out = w.shape[0]
    x_pad = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    windows = np.lib.stride_tricks.sliding_window_view(x_pad, (3, 3), axis=(1, 2))
    col = np.transpose(windows, (0, 3, 4, 1, 2)).reshape(c_in * 9, h * w_in)
    out = (w.reshape(c_out, c_in * 9) @ col).reshape(c_out, h, w_in) + b[:, None, None]
    return np.maximum(out, 0.0)


def _maxpool_2x2(x: np.ndarray) -> np.ndarray:
    c, h, w = x.shape
    return x[:, : (h // 2) * 2, : (w // 2) * 2].reshape(c, h // 2, 2, w // 2, 2).max(axis=(2, 4))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class PlantDiseasePredictor:
    """Zero-PyTorch, thread-safe NumPy inference wrapper for PlantDiseaseNet."""

    def __init__(
        self,
        model_path: Path = DEFAULT_NPZ_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.device = device or "cpu-numpy"
        self.class_names: List[str] = list(CLASS_NAMES)
        self.feature_mean = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        self.feature_std = np.ones(len(FEATURE_NAMES), dtype=np.float32)
        self.metadata: Dict = {}
        self.weights: Dict[str, np.ndarray] = {}
        self.load()

    def load(self) -> None:
        if not self.model_path.exists():
            if DEFAULT_MODEL_PATH.exists():
                from backend.export_numpy_model import export_pth_to_npz

                export_pth_to_npz(DEFAULT_MODEL_PATH, self.model_path)
            else:
                raise FileNotFoundError(
                    f"Model bundle not found at {self.model_path}. "
                    "Run `python -m backend.train` to generate the model."
                )

        with np.load(self.model_path, allow_pickle=False) as data:
            self.class_names = [str(c) for c in data["class_names"].tolist()]
            self.feature_mean = data["feature_mean"].astype(np.float32)
            self.feature_std = np.maximum(data["feature_std"].astype(np.float32), 1e-5)
            self.weights = {
                k: data[k].astype(np.float32)
                for k in data.files
                if k not in {"class_names", "feature_names", "feature_mean", "feature_std"}
            }

        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        else:
            self.metadata = {
                "architecture": "PlantDiseaseNet (4-Block CNN + Agronomic Pathology Fusion)",
                "classes": self.class_names,
            }

    def _forward_logits(self, img_chw: np.ndarray, norm_feat: np.ndarray) -> np.ndarray:
        x = img_chw
        for b_idx in range(4):
            x = _conv2d_3x3_relu(x, self.weights[f"b{b_idx}_c1_w"], self.weights[f"b{b_idx}_c1_b"])
            x = _conv2d_3x3_relu(x, self.weights[f"b{b_idx}_c2_w"], self.weights[f"b{b_idx}_c2_b"])
            x = _maxpool_2x2(x)

        vis_emb = x.mean(axis=(1, 2))
        path_emb = np.maximum(self.weights["path_w"] @ norm_feat + self.weights["path_b"], 0.0)
        fused = np.concatenate([vis_emb, path_emb], axis=0)
        hidden = np.maximum(self.weights["cls0_w"] @ fused + self.weights["cls0_b"], 0.0)
        return self.weights["cls3_w"] @ hidden + self.weights["cls3_b"]

    def predict(self, image: Image.Image) -> Dict:
        if not self.weights:
            self.load()

        t0 = time.perf_counter()
        analysis = extract_pathology_analysis(image, size=128)
        img_chw = preprocess_image_array(analysis["rgb_resized"])

        raw_feat = analysis["features"]
        norm_feat = ((raw_feat - self.feature_mean) / self.feature_std).astype(np.float32)

        logits = self._forward_logits(img_chw, norm_feat)
        probs = _softmax(logits)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        best_idx = int(np.argmax(probs))
        predicted_class = self.class_names[best_idx]
        confidence = float(probs[best_idx])

        ranked_probs = sorted(
            [
                {
                    "class_name": name,
                    "probability": round(float(prob) * 100.0, 2),
                    "badge_color": DISEASE_CATALOG[name]["badge_color"],
                }
                for name, prob in zip(self.class_names, probs)
            ],
            key=lambda item: item["probability"],
            reverse=True,
        )

        conf_pct = round(confidence * 100.0, 2)
        return {
            "predicted_class": predicted_class,
            "confidence_pct": conf_pct,
            "probabilities": ranked_probs,
            "disease_info": DISEASE_CATALOG[predicted_class],
            "voice_advisories": build_voice_payload(predicted_class, confidence_pct=conf_pct),
            "voice_audio_urls": get_prebuilt_audio_urls(predicted_class),
            "pathology_metrics": analysis["metrics"],
            "diagnostic_overlay": analysis["overlay_png_base64"],
            "inference_time_ms": round(elapsed_ms, 1),
            "model_info": {
                "architecture": self.metadata.get("architecture", "PlantDiseaseNet"),
                "device": str(self.device),
                "validation_accuracy_pct": self.metadata.get("validation_accuracy_pct"),
            },
        }
