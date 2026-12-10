"""Automated test suite for PlantDiseaseNet, pathology analyzer, knowledge base, and web assets."""

from __future__ import annotations

import io
import json
import unittest
from pathlib import Path

from PIL import Image

import app as root_app
from backend import app as backend_app_mod
from backend.app import FRONTEND_DIR, make_app
from backend.disease_knowledge import CLASS_NAMES, DISEASE_CATALOG, DOMAIN_PILLARS
from backend.model import PlantDiseasePredictor
from backend.pathology_features import FEATURE_NAMES, extract_pathology_analysis
from backend.train import SAMPLES_DIR, generate_demo_samples
from backend.voice_engine import AUDIO_DIR, get_prebuilt_audio_urls, synthesize_local_audio
from backend.voice_localization import build_voice_payload


class PlantDiseaseSystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not SAMPLES_DIR.exists() or len(list(SAMPLES_DIR.glob("*.png"))) < 5:
            generate_demo_samples()
        cls.predictor = PlantDiseasePredictor()

    def test_domain_pillars_and_catalog_complete(self) -> None:
        self.assertIn("agriculture", DOMAIN_PILLARS)
        self.assertIn("crop_health", DOMAIN_PILLARS)
        self.assertIn("plantvillage", DOMAIN_PILLARS)
        for cname in CLASS_NAMES:
            self.assertIn(cname, DISEASE_CATALOG)
            entry = DISEASE_CATALOG[cname]
            for key in ("scientific_name", "severity_level", "visual_symptoms", "recommended_actions", "prevention"):
                self.assertTrue(entry[key], f"Missing {key} for {cname}")

    def test_pathology_features_shape_and_overlay(self) -> None:
        sample_path = SAMPLES_DIR / "early_blight.png"
        with Image.open(sample_path) as img:
            analysis = extract_pathology_analysis(img, size=128)
        self.assertEqual(len(analysis["features"]), len(FEATURE_NAMES))
        self.assertTrue(analysis["overlay_png_base64"].startswith("data:image/png;base64,"))
        self.assertIn("chlorosis_yellow_pct", analysis["metrics"])

    def test_all_five_classes_predict_accurately(self) -> None:
        for cname in CLASS_NAMES:
            slug = cname.lower().replace(" ", "_")
            fpath = SAMPLES_DIR / f"{slug}.png"
            self.assertTrue(fpath.exists(), f"Missing sample image: {fpath}")
            with Image.open(fpath) as img:
                result = self.predictor.predict(img)
            self.assertEqual(
                result["predicted_class"],
                cname,
                f"Expected {cname} for {fpath.name}, got {result['predicted_class']} ({result['probabilities']})",
            )
            self.assertGreaterEqual(result["confidence_pct"], 50.0)
            self.assertEqual(len(result["probabilities"]), 5)
            self.assertTrue(result["diagnostic_overlay"].startswith("data:image/png;base64,"))
            self.assertIn("kn", result["voice_advisories"])
            self.assertIn("hi", result["voice_advisories"])

    def test_kannada_hindi_voice_payload_and_local_audio(self) -> None:
        for cname in CLASS_NAMES:
            payload = build_voice_payload(cname, confidence_pct=96.5)
            self.assertIn("kn", payload)
            self.assertIn("hi", payload)
            self.assertTrue(payload["kn"]["spoken_native"])
            self.assertTrue(payload["hi"]["spoken_native"])

            urls = get_prebuilt_audio_urls(cname)
            self.assertIn("kn", urls)
            self.assertIn("hi", urls)
            slug = cname.lower().replace(" ", "_")
            self.assertTrue((AUDIO_DIR / "kn" / f"{slug}.mp3").exists())
            self.assertTrue((AUDIO_DIR / "hi" / f"{slug}.mp3").exists())

        aud_kn = synthesize_local_audio("Early Blight", lang="kn", confidence_pct=98.4)
        self.assertGreater(len(aud_kn["audio_bytes"]), 1000)
        self.assertEqual(aud_kn["mime_type"], "audio/mpeg")
        aud_hi = synthesize_local_audio("Late Blight", lang="hi", confidence_pct=91.2)
        self.assertGreater(len(aud_hi["audio_bytes"]), 1000)
        self.assertEqual(aud_hi["mime_type"], "audio/mpeg")

    def test_tornado_app_routes_and_frontend_assets(self) -> None:
        app = make_app()
        self.assertIsNotNone(app)
        for rel in ("index.html", "css/styles.css", "js/app.js"):
            p = FRONTEND_DIR / rel
            self.assertTrue(p.exists(), f"Missing frontend file: {p}")
            self.assertGreater(p.stat().st_size, 200)

        meta_path = self.predictor.metadata_path
        self.assertTrue(meta_path.exists())
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(meta["validation_accuracy_pct"], 90.0)

    def test_render_wsgi_entrypoints_and_requests(self) -> None:
        self.assertTrue(callable(root_app.app))
        self.assertTrue(callable(root_app.application))
        self.assertTrue(callable(root_app.handler))
        self.assertTrue(callable(backend_app_mod.app))

        def call_wsgi(method: str, path: str, body: bytes = b"", content_type: str = "") -> tuple[str, dict, bytes]:
            captured: dict = {}

            def start_response(status: str, headers: list) -> None:
                captured["status"] = status
                captured["headers"] = {k.lower(): v for k, v in headers}

            environ = {
                "REQUEST_METHOD": method,
                "PATH_INFO": path,
                "QUERY_STRING": "",
                "CONTENT_TYPE": content_type,
                "CONTENT_LENGTH": str(len(body)),
                "HTTP_HOST": "agrovision-plant-disease.onrender.com",
                "HTTP_X_FORWARDED_PROTO": "https",
                "wsgi.url_scheme": "http",
                "wsgi.input": io.BytesIO(body),
            }
            chunks = b"".join(root_app.app(environ, start_response))
            return captured["status"], captured["headers"], chunks

        st, _, html = call_wsgi("GET", "/")
        self.assertEqual(st, "200 OK")
        self.assertIn(b"AgroVision AI", html)

        st, _, h_bytes = call_wsgi("GET", "/api/health")
        self.assertEqual(st, "200 OK")
        self.assertEqual(json.loads(h_bytes)["status"], "ok")

        payload = json.dumps({"sample_id": "early_blight"}).encode("utf-8")
        st, _, p_bytes = call_wsgi("POST", "/api/predict", body=payload, content_type="application/json")
        self.assertEqual(st, "200 OK")
        self.assertEqual(json.loads(p_bytes)["predicted_class"], "Early Blight")

        st, hdrs, mp3_bytes = call_wsgi("GET", "/audio/kn/early_blight.mp3")
        self.assertEqual(st, "200 OK")
        self.assertEqual(hdrs.get("content-type"), "audio/mpeg")
        self.assertGreater(len(mp3_bytes), 5000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
