"""Pure-Python WSGI application for Gunicorn / Render Python runtime compatibility."""

from __future__ import annotations

import base64
import io
import json
import mimetypes
import tempfile
import uuid
from datetime import datetime, timezone
from email.parser import BytesParser
from email.policy import default as default_email_policy
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Tuple
from urllib.parse import parse_qs

from PIL import Image, UnidentifiedImageError

from backend.disease_knowledge import CLASS_NAMES, DISEASE_CATALOG, DOMAIN_PILLARS
from backend.model import PlantDiseasePredictor
from backend.voice_engine import AUDIO_DIR, get_installed_sapi_voices, synthesize_local_audio
from backend.voice_localization import SUPPORTED_LANGUAGES


ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
SAMPLES_DIR = Path(__file__).resolve().parent / "data" / "samples"
STORAGE_DIR = Path(__file__).resolve().parent / "storage"
HISTORY_FILE = STORAGE_DIR / "history.json"

_PREDICTOR_HOLDER: Dict[str, PlantDiseasePredictor] = {}


def _get_predictor() -> PlantDiseasePredictor:
    if "predictor" not in _PREDICTOR_HOLDER:
        try:
            _PREDICTOR_HOLDER["predictor"] = PlantDiseasePredictor()
        except FileNotFoundError:
            from backend.train import train_model

            train_model(samples_per_class=240, epochs=14)
            _PREDICTOR_HOLDER["predictor"] = PlantDiseasePredictor()
    if not SAMPLES_DIR.exists() or len(list(SAMPLES_DIR.glob("*.png"))) < len(CLASS_NAMES):
        from backend.train import generate_demo_samples

        generate_demo_samples()
    return _PREDICTOR_HOLDER["predictor"]


def _get_history_file() -> Path:
    try:
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        probe = STORAGE_DIR / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return HISTORY_FILE
    except OSError:
        return Path(tempfile.gettempdir()) / "agrovision_history.json"


def _load_history() -> List[Dict[str, Any]]:
    target = _get_history_file()
    if not target.exists():
        return []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _append_history(entry: Dict[str, Any], max_items: int = 50) -> List[Dict[str, Any]]:
    target = _get_history_file()
    items = _load_history()
    items.insert(0, entry)
    items = items[:max_items]
    target.write_text(json.dumps(items, indent=2), encoding="utf-8")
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


def _parse_multipart(content_type: str, body: bytes) -> Dict[str, List[Tuple[str, bytes]]]:
    """Parse multipart/form-data without deprecated cgi module."""
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
    msg = BytesParser(policy=default_email_policy).parsebytes(raw_msg)
    fields: Dict[str, List[Tuple[str, bytes]]] = {}
    if not msg.is_multipart():
        return fields
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename() or "uploaded_leaf.png"
        payload = part.get_payload(decode=True) or b""
        fields.setdefault(name, []).append((filename, payload))
    return fields


def _cors_headers() -> List[Tuple[str, str]]:
    return [
        ("Access-Control-Allow-Origin", "*"),
        ("Access-Control-Allow-Headers", "Content-Type, Authorization"),
        ("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"),
    ]


def _json_response(
    start_response: Callable,
    payload: Any,
    status: str = "200 OK",
) -> List[bytes]:
    body = json.dumps(payload).encode("utf-8")
    headers = _cors_headers() + [
        ("Content-Type", "application/json; charset=utf-8"),
        ("Content-Length", str(len(body))),
    ]
    start_response(status, headers)
    return [body]


def _bytes_response(
    start_response: Callable,
    data: bytes,
    content_type: str,
    status: str = "200 OK",
    cache_control: str | None = None,
) -> List[bytes]:
    headers = _cors_headers() + [
        ("Content-Type", content_type),
        ("Content-Length", str(len(data))),
    ]
    if cache_control:
        headers.append(("Cache-Control", cache_control))
    start_response(status, headers)
    return [data]


def _serve_static_file(start_response: Callable, base_dir: Path, rel_path: str) -> List[bytes]:
    clean_rel = rel_path.lstrip("/")
    target = (base_dir / clean_rel).resolve()
    base_resolved = base_dir.resolve()
    if base_resolved not in target.parents and target != base_resolved:
        return _json_response(start_response, {"error": "Forbidden"}, status="403 Forbidden")
    if not target.is_file():
        return _json_response(start_response, {"error": "Not found"}, status="404 Not Found")
    mime, _ = mimetypes.guess_type(str(target))
    return _bytes_response(start_response, target.read_bytes(), mime or "application/octet-stream")


def _read_request_body(environ: Dict[str, Any]) -> bytes:
    try:
        length = int(environ.get("CONTENT_LENGTH") or 0)
    except ValueError:
        length = 0
    if length <= 0:
        return b""
    return environ["wsgi.input"].read(length)


def wsgi_app(environ: Dict[str, Any], start_response: Callable) -> Iterable[bytes]:
    """PEP 3333 WSGI callable for Gunicorn / Render Python runtime."""
    method = (environ.get("REQUEST_METHOD") or "GET").upper()
    path = environ.get("PATH_INFO") or "/"
    query = parse_qs(environ.get("QUERY_STRING") or "")

    if method == "OPTIONS":
        start_response("204 No Content", _cors_headers())
        return [b""]

    if method == "GET" and path == "/":
        index_path = FRONTEND_DIR / "index.html"
        return _bytes_response(
            start_response,
            index_path.read_bytes(),
            "text/html; charset=utf-8",
            cache_control="no-store",
        )

    if method == "GET" and path.startswith("/css/"):
        return _serve_static_file(start_response, FRONTEND_DIR / "css", path[len("/css/"):])
    if method == "GET" and path.startswith("/js/"):
        return _serve_static_file(start_response, FRONTEND_DIR / "js", path[len("/js/"):])
    if method == "GET" and path.startswith("/samples/"):
        return _serve_static_file(start_response, SAMPLES_DIR, path[len("/samples/"):])
    if method == "GET" and path.startswith("/audio/"):
        return _serve_static_file(start_response, AUDIO_DIR, path[len("/audio/"):])

    if method == "GET" and path == "/api/health":
        predictor = _get_predictor()
        host_hdr = environ.get("HTTP_HOST") or "127.0.0.1:8000"
        scheme = environ.get("HTTP_X_FORWARDED_PROTO") or environ.get("wsgi.url_scheme") or "http"
        return _json_response(
            start_response,
            {
                "status": "ok",
                "service": "AI-Based Plant Disease Image Classification System",
                "classes": predictor.class_names,
                "device": str(predictor.device),
                "lan_url": f"{scheme}://{host_hdr}",
                "model_metadata": predictor.metadata,
            },
        )

    if method == "GET" and path == "/api/overview":
        predictor = _get_predictor()
        return _json_response(
            start_response,
            {
                "pillars": DOMAIN_PILLARS,
                "classes": CLASS_NAMES,
                "disease_catalog": DISEASE_CATALOG,
                "model_metadata": predictor.metadata,
            },
        )

    if method == "GET" and path == "/api/samples":
        _get_predictor()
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
        return _json_response(start_response, {"samples": samples})

    if method == "POST" and path == "/api/predict":
        predictor = _get_predictor()
        content_type = environ.get("CONTENT_TYPE") or ""
        raw_body = _read_request_body(environ)
        filename = "uploaded_leaf.png"
        try:
            if "multipart/form-data" in content_type:
                fields = _parse_multipart(content_type, raw_body)
                files = fields.get("file") or fields.get("image") or []
                if not files:
                    return _json_response(
                        start_response,
                        {"error": "No file field found in multipart upload."},
                        status="400 Bad Request",
                    )
                filename, file_bytes = files[0]
                image = _decode_image_bytes(file_bytes)
            else:
                body = json.loads(raw_body.decode("utf-8") or "{}")
                if "sample_id" in body and body["sample_id"]:
                    slug = str(body["sample_id"]).strip().lower().replace(" ", "_")
                    sample_path = (SAMPLES_DIR / f"{slug}.png").resolve()
                    if not sample_path.exists() or sample_path.parent != SAMPLES_DIR.resolve():
                        return _json_response(
                            start_response,
                            {"error": f"Sample '{slug}' not found."},
                            status="404 Not Found",
                        )
                    filename = sample_path.name
                    with Image.open(sample_path) as im:
                        image = im.convert("RGB")
                elif "image_base64" in body and body["image_base64"]:
                    filename = str(body.get("filename") or filename)
                    image = _decode_base64_image(str(body["image_base64"]))
                else:
                    return _json_response(
                        start_response,
                        {"error": "Provide a multipart 'file', JSON 'image_base64', or 'sample_id'."},
                        status="400 Bad Request",
                    )
        except (ValueError, json.JSONDecodeError) as exc:
            return _json_response(start_response, {"error": str(exc)}, status="400 Bad Request")

        result = predictor.predict(image)
        scan_id = str(uuid.uuid4())[:8]
        timestamp = datetime.now(timezone.utc).isoformat()

        thumb = image.copy()
        thumb.thumbnail((72, 72), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        thumb.save(buf, format="PNG")
        thumb_b64 = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"

        _append_history(
            {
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
        )
        result["scan_id"] = scan_id
        result["timestamp"] = timestamp
        result["filename"] = filename
        return _json_response(start_response, result)

    if method == "POST" and path == "/api/predict-batch":
        predictor = _get_predictor()
        content_type = environ.get("CONTENT_TYPE") or ""
        raw_body = _read_request_body(environ)
        fields = _parse_multipart(content_type, raw_body) if "multipart/form-data" in content_type else {}
        files = fields.get("files") or fields.get("file") or []
        if not files:
            return _json_response(
                start_response,
                {"error": "Upload one or more files under field 'files'."},
                status="400 Bad Request",
            )
        results: List[Dict[str, Any]] = []
        for fname, fbytes in files[:20]:
            try:
                img = _decode_image_bytes(fbytes)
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
        return _json_response(
            start_response,
            {
                "total_processed": len(results),
                "class_summary": class_counts,
                "results": results,
            },
        )

    if method == "GET" and path == "/api/history":
        return _json_response(start_response, {"history": _load_history()})

    if method == "DELETE" and path == "/api/history":
        target = _get_history_file()
        if target.exists():
            target.unlink()
        return _json_response(start_response, {"status": "cleared", "history": []})

    if method == "GET" and path == "/api/voice-capabilities":
        prebuilt_count = len(list(AUDIO_DIR.rglob("*.mp3"))) if AUDIO_DIR.exists() else 0
        return _json_response(
            start_response,
            {
                "languages": SUPPORTED_LANGUAGES,
                "prebuilt_native_audio_files": prebuilt_count,
                "local_sapi_voices": get_installed_sapi_voices(),
            },
        )

    if method == "POST" and path == "/api/speak":
        raw_body = _read_request_body(environ)
        try:
            body = json.loads(raw_body.decode("utf-8") or "{}")
            class_name = str(body.get("class_name") or "Healthy")
            if class_name not in CLASS_NAMES:
                return _json_response(
                    start_response,
                    {"error": f"Unknown class_name '{class_name}'."},
                    status="400 Bad Request",
                )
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
            return _json_response(start_response, {"error": str(exc)}, status="400 Bad Request")
        except RuntimeError as exc:
            return _json_response(start_response, {"error": str(exc)}, status="500 Internal Server Error")

        fmt = (query.get("format", ["json"])[0]).lower()
        mime_type = result["mime_type"]
        if fmt == "audio":
            return _bytes_response(start_response, result["audio_bytes"], mime_type)

        audio_b64 = base64.b64encode(result["audio_bytes"]).decode("ascii")
        return _json_response(
            start_response,
            {
                "language": result["language"],
                "mode": result["mode"],
                "voice_name": result["voice_name"],
                "mime_type": mime_type,
                "spoken_text": result["spoken_text"],
                "native_script": result["native_script"],
                "audio_url": result.get("audio_url"),
                "audio_data_url": f"data:{mime_type};base64,{audio_b64}",
            },
        )

    return _json_response(start_response, {"error": "Not found"}, status="404 Not Found")


app = wsgi_app
application = wsgi_app
