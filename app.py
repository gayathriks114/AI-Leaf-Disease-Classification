"""Tornado async web server & REST API for AI-Based Plant Disease Image Classification."""

from __future__ import annotations

import base64
import io
import json
import os
import socket
import uuid
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import tornado.ioloop
import tornado.web
from PIL import Image, UnidentifiedImageError

from backend.disease_knowledge import CLASS_NAMES, DISEASE_CATALOG, DOMAIN_PILLARS
from backend.model import PlantDiseasePredictor
from backend.voice_engine import AUDIO_DIR, get_installed_sapi_voices, synthesize_local_audio
from backend.voice_localization import SUPPORTED_LANGUAGES
from backend.wsgi import application, wsgi_app

# Export top-level WSGI entrypoints for cloud hosts (e.g. Render / Gunicorn)
app = wsgi_app
handler = wsgi_app


ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
SAMPLES_DIR = Path(__file__).resolve().parent / "data" / "samples"
STORAGE_DIR = Path(__file__).resolve().parent / "storage"
HISTORY_FILE = STORAGE_DIR / "history.json"


def _ensure_ready(predictor_holder: Dict[str, PlantDiseasePredictor]) -> PlantDiseasePredictor:
    """Lazy-load or auto-train model if checkpoint is missing."""
    if "predictor" not in predictor_holder:
        try:
            predictor_holder["predictor"] = PlantDiseasePredictor()
        except FileNotFoundError:
            from backend.train import train_model

            train_model(samples_per_class=240, epochs=14)
            predictor_holder["predictor"] = PlantDiseasePredictor()
    if not SAMPLES_DIR.exists() or len(list(SAMPLES_DIR.glob("*.png"))) < len(CLASS_NAMES):
        from backend.train import generate_demo_samples

        generate_demo_samples()
    return predictor_holder["predictor"]


def _load_history() -> List[Dict[str, Any]]:
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _append_history(entry: Dict[str, Any], max_items: int = 50) -> List[Dict[str, Any]]:
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    items = _load_history()
    items.insert(0, entry)
    items = items[:max_items]
    HISTORY_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")
    return items


def _decode_image_bytes(raw_bytes: bytes) -> Image.Image:
    if not raw_bytes:
        raise ValueError("Uploaded image payload is empty.")
    if len(raw_bytes) > 15 * 1024 * 1024:
        raise ValueError("Image exceeds 15 MB size limit.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Unsupported or corrupted image file. Please upload PNG, JPG, or WEBP.") from exc


def _decode_base64_image(b64_str: str) -> Image.Image:
    if "," in b64_str and b64_str.strip().startswith("data:"):
        b64_str = b64_str.split(",", 1)[1]
    try:
        raw = base64.b64decode(b64_str, validate=False)
    except Exception as exc:
        raise ValueError("Invalid base64 image string.") from exc
    return _decode_image_bytes(raw)


class BaseAPIHandler(tornado.web.RequestHandler):
    """Base handler with CORS headers and JSON error helpers."""

    def initialize(self, predictor_holder: Dict[str, PlantDiseasePredictor]) -> None:
        self.predictor_holder = predictor_holder

    def set_default_headers(self) -> None:
        self.set_header("Access-Control-Allow-Origin", "*")
        self.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")

    def options(self, *args: Any, **kwargs: Any) -> None:
        self.set_status(204)
        self.finish()

    def write_json(self, payload: Any, status_code: int = 200) -> None:
        self.set_status(status_code)
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.finish(json.dumps(payload))


def _get_lan_ip() -> str:
    """Best-effort detection of the host machine's LAN IPv4 address for phone access."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return str(sock.getsockname()[0])
    except Exception:
        return "127.0.0.1"
    finally:
        sock.close()


class HealthHandler(BaseAPIHandler):
    def get(self) -> None:
        predictor = _ensure_ready(self.predictor_holder)
        lan_ip = _get_lan_ip()
        port = self.request.host.split(":")[-1] if ":" in self.request.host else "8000"
        self.write_json(
            {
                "status": "ok",
                "service": "AI-Based Plant Disease Image Classification System",
                "classes": predictor.class_names,
                "device": str(predictor.device),
                "lan_url": f"http://{lan_ip}:{port}",
                "model_metadata": predictor.metadata,
            }
        )


class OverviewHandler(BaseAPIHandler):
    def get(self) -> None:
        predictor = _ensure_ready(self.predictor_holder)
        self.write_json(
            {
                "pillars": DOMAIN_PILLARS,
                "classes": CLASS_NAMES,
                "disease_catalog": DISEASE_CATALOG,
                "model_metadata": predictor.metadata,
            }
        )


class SamplesHandler(BaseAPIHandler):
    def get(self) -> None:
        _ensure_ready(self.predictor_holder)
        samples = []
        for cname in CLASS_NAMES:
            slug = cname.lower().replace(" ", "_")
            fpath = SAMPLES_DIR / f"{slug}.png"
            if fpath.exists():
                samples.append(
                    {
                        "id": slug,
                        "class_name": cname,
                        "filename": f"{slug}.png",
                        "image_url": f"/samples/{slug}.png",
                        "badge_color": DISEASE_CATALOG[cname]["badge_color"],
                        "scientific_name": DISEASE_CATALOG[cname]["scientific_name"],
                    }
                )
        self.write_json({"samples": samples})


class PredictHandler(BaseAPIHandler):
    def post(self) -> None:
        predictor = _ensure_ready(self.predictor_holder)
        filename = "uploaded_leaf.png"
        image: Image.Image | None = None

        content_type = self.request.headers.get("Content-Type", "")
        try:
            if "multipart/form-data" in content_type:
                files = self.request.files.get("file") or self.request.files.get("image")
                if not files:
                    self.write_json({"error": "No file field found in multipart upload."}, status_code=400)
                    return
                file_obj = files[0]
                filename = file_obj.get("filename") or filename
                image = _decode_image_bytes(file_obj["body"])
            else:
                body = json.loads(self.request.body.decode("utf-8") or "{}")
                if "sample_id" in body and body["sample_id"]:
                    slug = str(body["sample_id"]).strip().lower().replace(" ", "_")
                    sample_path = (SAMPLES_DIR / f"{slug}.png").resolve()
                    if not sample_path.exists() or sample_path.parent != SAMPLES_DIR.resolve():
                        self.write_json({"error": f"Sample '{slug}' not found."}, status_code=404)
                        return
                    filename = sample_path.name
                    with Image.open(sample_path) as im:
                        image = im.convert("RGB")
                elif "image_base64" in body and body["image_base64"]:
                    filename = str(body.get("filename") or filename)
                    image = _decode_base64_image(str(body["image_base64"]))
                else:
                    self.write_json(
                        {"error": "Provide a multipart 'file', JSON 'image_base64', or 'sample_id'."},
                        status_code=400,
                    )
                    return
        except (ValueError, json.JSONDecodeError) as exc:
            self.write_json({"error": str(exc)}, status_code=400)
            return

        result = predictor.predict(image)
        scan_id = str(uuid.uuid4())[:8]
        timestamp = datetime.now(timezone.utc).isoformat()

        # Compact thumbnail for history
        thumb = image.copy()
        thumb.thumbnail((72, 72), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        thumb.save(buf, format="PNG")
        thumb_b64 = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"

        history_entry = {
            "scan_id": scan_id,
            "timestamp": timestamp,
            "filename": filename,
            "predicted_class": result["predicted_class"],
            "confidence_pct": result["confidence_pct"],
            "severity_level": result["disease_info"]["severity_level"],
            "badge_color": result["disease_info"]["badge_color"],
            "inference_time_ms": result["inference_time_ms"],
            "thumbnail": thumb_b64,
        }
        _append_history(history_entry)

        result["scan_id"] = scan_id
        result["timestamp"] = timestamp
        result["filename"] = filename
        self.write_json(result)


class BatchPredictHandler(BaseAPIHandler):
    def post(self) -> None:
        predictor = _ensure_ready(self.predictor_holder)
        files = self.request.files.get("files") or self.request.files.get("file") or []
        if not files:
            self.write_json({"error": "Upload one or more files under field 'files'."}, status_code=400)
            return

        results: List[Dict[str, Any]] = []
        for fobj in files[:20]:
            fname = fobj.get("filename") or "leaf.png"
            try:
                img = _decode_image_bytes(fobj["body"])
                pred = predictor.predict(img)
                results.append(
                    {
                        "filename": fname,
                        "status": "ok",
                        "predicted_class": pred["predicted_class"],
                        "confidence_pct": pred["confidence_pct"],
                        "severity_level": pred["disease_info"]["severity_level"],
                        "badge_color": pred["disease_info"]["badge_color"],
                        "inference_time_ms": pred["inference_time_ms"],
                        "pathology_metrics": pred["pathology_metrics"],
                    }
                )
            except ValueError as exc:
                results.append({"filename": fname, "status": "error", "error": str(exc)})

        class_counts = {c: 0 for c in CLASS_NAMES}
        for item in results:
            if item.get("status") == "ok":
                class_counts[item["predicted_class"]] += 1

        self.write_json(
            {
                "total_processed": len(results),
                "class_summary": class_counts,
                "results": results,
            }
        )


class HistoryHandler(BaseAPIHandler):
    def get(self) -> None:
        self.write_json({"history": _load_history()})

    def delete(self) -> None:
        if HISTORY_FILE.exists():
            HISTORY_FILE.unlink()
        self.write_json({"status": "cleared", "history": []})


class VoiceCapabilitiesHandler(BaseAPIHandler):
    def get(self) -> None:
        prebuilt_count = len(list(AUDIO_DIR.rglob("*.mp3"))) if AUDIO_DIR.exists() else 0
        self.write_json(
            {
                "languages": SUPPORTED_LANGUAGES,
                "prebuilt_native_audio_files": prebuilt_count,
                "local_sapi_voices": get_installed_sapi_voices(),
            }
        )


class SpeakHandler(BaseAPIHandler):
    def post(self) -> None:
        try:
            body = json.loads(self.request.body.decode("utf-8") or "{}")
            class_name = str(body.get("class_name") or "Healthy")
            if class_name not in CLASS_NAMES:
                self.write_json({"error": f"Unknown class_name '{class_name}'."}, status_code=400)
                return
            lang = str(body.get("lang") or "kn").lower()
            conf = body.get("confidence_pct")
            conf_val = float(conf) if conf is not None else None
            rate = int(body.get("rate", 0))
            prefer_dynamic = bool(body.get("prefer_dynamic", False))
            result = synthesize_local_audio(
                class_name=class_name,
                lang=lang,
                confidence_pct=conf_val,
                rate=rate,
                prefer_dynamic=prefer_dynamic,
            )
        except (ValueError, json.JSONDecodeError) as exc:
            self.write_json({"error": str(exc)}, status_code=400)
            return
        except RuntimeError as exc:
            self.write_json({"error": str(exc)}, status_code=500)
            return

        mime_type = result["mime_type"]
        if self.get_argument("format", "json").lower() == "audio":
            self.set_header("Content-Type", mime_type)
            self.finish(result["audio_bytes"])
            return

        audio_b64 = base64.b64encode(result["audio_bytes"]).decode("ascii")
        self.write_json(
            {
                "language": result["language"],
                "mode": result["mode"],
                "voice_name": result["voice_name"],
                "mime_type": mime_type,
                "spoken_text": result["spoken_text"],
                "native_script": result["native_script"],
                "audio_url": result.get("audio_url"),
                "audio_data_url": f"data:{mime_type};base64,{audio_b64}",
            }
        )


class IndexHandler(tornado.web.RequestHandler):
    def get(self) -> None:
        index_path = FRONTEND_DIR / "index.html"
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.set_header("Cache-Control", "no-store")
        self.finish(index_path.read_text(encoding="utf-8"))


def make_app() -> tornado.web.Application:
    predictor_holder: Dict[str, PlantDiseasePredictor] = {}
    _ensure_ready(predictor_holder)

    return tornado.web.Application(
        [
            (r"/api/health", HealthHandler, {"predictor_holder": predictor_holder}),
            (r"/api/overview", OverviewHandler, {"predictor_holder": predictor_holder}),
            (r"/api/samples", SamplesHandler, {"predictor_holder": predictor_holder}),
            (r"/api/predict", PredictHandler, {"predictor_holder": predictor_holder}),
            (r"/api/predict-batch", BatchPredictHandler, {"predictor_holder": predictor_holder}),
            (r"/api/history", HistoryHandler, {"predictor_holder": predictor_holder}),
            (r"/api/voice-capabilities", VoiceCapabilitiesHandler, {"predictor_holder": predictor_holder}),
            (r"/api/speak", SpeakHandler, {"predictor_holder": predictor_holder}),
            (r"/audio/(.*)", tornado.web.StaticFileHandler, {"path": str(AUDIO_DIR)}),
            (r"/samples/(.*)", tornado.web.StaticFileHandler, {"path": str(SAMPLES_DIR)}),
            (r"/css/(.*)", tornado.web.StaticFileHandler, {"path": str(FRONTEND_DIR / "css")}),
            (r"/js/(.*)", tornado.web.StaticFileHandler, {"path": str(FRONTEND_DIR / "js")}),
            (r"/", IndexHandler),
        ],
        debug=False,
    )


def serve(host: str = "0.0.0.0", port: int = 8000, open_browser: bool = False) -> None:
    app = make_app()
    app.listen(port, address=host)
    local_url = f"http://127.0.0.1:{port}"
    lan_ip = _get_lan_ip()
    lan_url = f"http://{lan_ip}:{port}"
    print(f"Local PC URL:   {local_url}", flush=True)
    if host == "0.0.0.0":
        print(f"Phone / LAN URL: {lan_url} (connect phones to the same Wi-Fi)", flush=True)
    if open_browser:
        tornado.ioloop.IOLoop.current().call_later(0.25, lambda: webbrowser.open(local_url))
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    env_host = os.environ.get("HOST", "0.0.0.0")
    env_port = int(os.environ.get("PORT", "8000"))
    serve(host=env_host, port=env_port)
