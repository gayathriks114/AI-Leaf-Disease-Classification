"""PyTorch PlantDiseaseNet CNN + Agronomic Pathology Fusion Model & Inference Engine."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from backend.disease_knowledge import CLASS_NAMES, DISEASE_CATALOG
from backend.pathology_features import FEATURE_NAMES, extract_pathology_analysis
from backend.voice_engine import get_prebuilt_audio_urls
from backend.voice_localization import build_voice_payload


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "plant_disease_net.pth"
DEFAULT_METADATA_PATH = Path(__file__).resolve().parent / "models" / "model_metadata.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ConvBlock(nn.Module):
    """Compact convolutional feature block with BatchNorm and ReLU."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = True) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PlantDiseaseNet(nn.Module):
    """Dual-branch PyTorch CNN + Leaf Pathology Feature Network for PlantVillage classes."""

    def __init__(self, num_classes: int = 5, num_features: int = len(FEATURE_NAMES)) -> None:
        super().__init__()
        self.cnn_backbone = nn.Sequential(
            ConvBlock(3, 24, pool=True),    # 128 -> 64
            ConvBlock(24, 48, pool=True),   # 64 -> 32
            ConvBlock(48, 96, pool=True),   # 32 -> 16
            ConvBlock(96, 128, pool=True),  # 16 -> 8
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.pathology_mlp = nn.Sequential(
            nn.Linear(num_features, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, image_tensor: torch.Tensor, pathology_tensor: torch.Tensor) -> torch.Tensor:
        vis_emb = self.cnn_backbone(image_tensor)
        path_emb = self.pathology_mlp(pathology_tensor)
        fused = torch.cat([vis_emb, path_emb], dim=1)
        return self.classifier(fused)


def preprocess_image_tensor(rgb_norm: np.ndarray) -> torch.Tensor:
    """Normalize HxWx3 float32 RGB [0, 1] into 1x3xHxW PyTorch tensor."""
    normed = (rgb_norm - IMAGENET_MEAN[None, None, :]) / IMAGENET_STD[None, None, :]
    chw = np.transpose(normed, (2, 0, 1)).astype(np.float32)
    return torch.from_numpy(chw).unsqueeze(0)


class PlantDiseasePredictor:
    """Thread-safe inference wrapper for PlantDiseaseNet."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
        device: Optional[str] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.class_names: List[str] = list(CLASS_NAMES)
        self.feature_mean = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        self.feature_std = np.ones(len(FEATURE_NAMES), dtype=np.float32)
        self.metadata: Dict = {}
        self.model: Optional[PlantDiseaseNet] = None
        self.load()

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model checkpoint not found at {self.model_path}. "
                "Run `python -m backend.train` to train the model."
            )

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self.class_names = checkpoint.get("class_names", list(CLASS_NAMES))
        self.feature_mean = np.array(checkpoint["feature_mean"], dtype=np.float32)
        self.feature_std = np.maximum(np.array(checkpoint["feature_std"], dtype=np.float32), 1e-5)

        model = PlantDiseaseNet(
            num_classes=len(self.class_names),
            num_features=len(FEATURE_NAMES),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()
        self.model = model

        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        else:
            self.metadata = {
                "architecture": "PlantDiseaseNet (4-Block CNN + Agronomic Pathology Fusion)",
                "classes": self.class_names,
            }

    def predict(self, image: Image.Image) -> Dict:
        if self.model is None:
            self.load()

        t0 = time.perf_counter()
        analysis = extract_pathology_analysis(image, size=128)
        rgb_tensor = preprocess_image_tensor(analysis["rgb_resized"]).to(self.device)

        raw_feat = analysis["features"]
        norm_feat = (raw_feat - self.feature_mean) / self.feature_std
        feat_tensor = torch.from_numpy(norm_feat).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(rgb_tensor, feat_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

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
