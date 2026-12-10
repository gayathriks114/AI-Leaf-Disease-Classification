"""Local Kannada, Hindi, and English audio voice engine (pre-built native MP3 + optional SAPI fallback)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

from backend.voice_localization import SUPPORTED_LANGUAGES, build_voice_payload

AUDIO_DIR = Path(__file__).resolve().parent / "data" / "audio"
TTS_CACHE_DIR = Path(__file__).resolve().parent / "storage" / "tts_cache"

NEURAL_VOICES: Dict[str, str] = {
    "kn": "kn-IN-SapnaNeural",
    "hi": "hi-IN-SwaraNeural",
    "en": "en-IN-NeerjaNeural",
}


@lru_cache(maxsize=1)
def get_installed_sapi_voices() -> List[Dict[str, str]]:
    """Query local Windows System.Speech installed voices (cached)."""
    if os.name != "nt":
        return []
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.GetInstalledVoices() | ForEach-Object { "
        "$v = $_.VoiceInfo; "
        "Write-Output ($v.Name + '|' + $v.Culture.Name + '|' + $v.Gender) "
        "}"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        voices = []
        for line in proc.stdout.splitlines():
            parts = line.strip().split("|")
            if len(parts) >= 2:
                voices.append(
                    {
                        "name": parts[0],
                        "culture": parts[1],
                        "gender": parts[2] if len(parts) > 2 else "Neutral",
                    }
                )
        return voices
    except Exception:
        return []


def get_prebuilt_audio_urls(class_name: str) -> Dict[str, str]:
    """Return local static audio URLs for pre-built native Kannada, Hindi, and English MP3 files."""
    slug = class_name.lower().replace(" ", "_")
    urls: Dict[str, str] = {}
    for lang in SUPPORTED_LANGUAGES:
        mp3_path = AUDIO_DIR / lang / f"{slug}.mp3"
        if mp3_path.exists():
            urls[lang] = f"/audio/{lang}/{slug}.mp3"
    return urls


def synthesize_local_audio(
    class_name: str,
    lang: str = "kn",
    confidence_pct: float | None = None,
    rate: int = 0,
    prefer_dynamic: bool = False,
) -> Dict:
    """Return native Kannada, Hindi, or English audio bytes (pre-built MP3 first, optional live neural, SAPI fallback)."""
    if lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language '{lang}'. Choose one of: {', '.join(SUPPORTED_LANGUAGES)}")

    slug = class_name.lower().replace(" ", "_")
    advisories = build_voice_payload(class_name=class_name, confidence_pct=confidence_pct)
    entry = advisories[lang]
    prebuilt_path = AUDIO_DIR / lang / f"{slug}.mp3"

    # 1. Optional live confidence-aware neural MP3 (cached locally)
    if prefer_dynamic and confidence_pct is not None:
        try:
            import edge_tts

            TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            voice_name = NEURAL_VOICES[lang]
            text = entry["spoken_native"]
            key = hashlib.sha256(f"{voice_name}|{text}".encode("utf-8")).hexdigest()[:20]
            cached_mp3 = TTS_CACHE_DIR / f"{lang}_{key}.mp3"
            if not cached_mp3.exists():
                async def _save() -> None:
                    comm = edge_tts.Communicate(text=text, voice=voice_name)
                    await comm.save(str(cached_mp3))

                asyncio.run(_save())
            if cached_mp3.exists() and cached_mp3.stat().st_size > 0:
                return {
                    "audio_bytes": cached_mp3.read_bytes(),
                    "mime_type": "audio/mpeg",
                    "mode": "neural_native_mp3",
                    "voice_name": voice_name,
                    "language": lang,
                    "spoken_text": text,
                    "native_script": entry["spoken_native"],
                    "audio_url": prebuilt_path.exists() and f"/audio/{lang}/{slug}.mp3" or None,
                }
        except Exception:
            pass

    # 2. Pre-built local offline native MP3 (zero network required)
    if prebuilt_path.exists() and prebuilt_path.stat().st_size > 0:
        return {
            "audio_bytes": prebuilt_path.read_bytes(),
            "mime_type": "audio/mpeg",
            "mode": "local_native_mp3",
            "voice_name": NEURAL_VOICES.get(lang, "Native Neural Audio"),
            "language": lang,
            "spoken_text": entry["spoken_native"],
            "native_script": entry["spoken_native"],
            "audio_url": f"/audio/{lang}/{slug}.mp3",
        }

    # 3. Windows SAPI WAV fallback if MP3 assets are absent
    return synthesize_local_wav(class_name=class_name, lang=lang, confidence_pct=confidence_pct, rate=rate)


def synthesize_local_wav(
    class_name: str,
    lang: str = "kn",
    confidence_pct: float | None = None,
    rate: int = 0,
) -> Dict:
    """Synthesize a local Windows SAPI WAV audio file as fallback."""
    if lang not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language '{lang}'. Choose one of: {', '.join(SUPPORTED_LANGUAGES)}")

    rate = max(-4, min(4, int(rate)))
    advisories = build_voice_payload(class_name=class_name, confidence_pct=confidence_pct)
    entry = advisories[lang]

    voices = get_installed_sapi_voices()
    target_bcp = entry["bcp47"].lower()
    lang_prefix = lang.lower() + "-"

    native_sapi_voice = next(
        (v for v in voices if v["culture"].lower() == target_bcp or v["culture"].lower().startswith(lang_prefix)),
        None,
    )

    if native_sapi_voice is not None:
        text_to_speak = entry["spoken_native"]
        voice_name = native_sapi_voice["name"]
        mode = "local_sapi_native"
    else:
        text_to_speak = entry["spoken_phonetic"]
        fallback_voice = next(
            (v for v in voices if v["culture"].lower() == "en-in"),
            voices[0] if voices else None,
        )
        voice_name = fallback_voice["name"] if fallback_voice else ""
        mode = "local_sapi_phonetic"

    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(f"{mode}|{voice_name}|{rate}|{text_to_speak}".encode("utf-8")).hexdigest()[:20]
    wav_path = TTS_CACHE_DIR / f"{lang}_{cache_key}.wav"

    if not wav_path.exists():
        if os.name != "nt":
            raise RuntimeError("Local SAPI WAV synthesis is only supported on Windows hosts.")

        b64_text = base64.b64encode(text_to_speak.encode("utf-8")).decode("ascii")
        b64_voice = base64.b64encode(voice_name.encode("utf-8")).decode("ascii")
        tmp_out = wav_path.with_suffix(".tmp.wav")

        ps_script = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voiceName = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{b64_voice}'))
$text = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{b64_text}'))
if ($voiceName -ne '') {{
  try {{ $synth.SelectVoice($voiceName) }} catch {{}}
}}
$synth.Rate = {rate}
$synth.Volume = 100
$synth.SetOutputToWaveFile('{str(tmp_out).replace("'", "''")}')
$synth.Speak($text)
$synth.Dispose()
"""
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0 or not tmp_out.exists():
            raise RuntimeError(f"Local speech synthesis failed: {proc.stderr.strip()}")
        tmp_out.replace(wav_path)

    wav_bytes = wav_path.read_bytes()
    return {
        "audio_bytes": wav_bytes,
        "wav_bytes": wav_bytes,
        "mime_type": "audio/wav",
        "mode": mode,
        "voice_name": voice_name or "Default SAPI",
        "language": lang,
        "spoken_text": text_to_speak,
        "native_script": entry["spoken_native"],
        "audio_url": None,
    }
