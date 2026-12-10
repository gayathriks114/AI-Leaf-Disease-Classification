"""Pre-generate native neural Kannada, Hindi, and English audio files for all 5 Crop Health classes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Dict

import edge_tts

from backend.disease_knowledge import CLASS_NAMES
from backend.voice_localization import build_voice_payload

AUDIO_DIR = Path(__file__).resolve().parent / "data" / "audio"

NEURAL_VOICES: Dict[str, str] = {
    "kn": "kn-IN-SapnaNeural",
    "hi": "hi-IN-SwaraNeural",
    "en": "en-IN-NeerjaNeural",
}


async def generate_all_voice_assets(output_dir: Path = AUDIO_DIR) -> int:
    """Synthesize MP3 audio files for every (class_name, language) pair."""
    count = 0
    for cname in CLASS_NAMES:
        slug = cname.lower().replace(" ", "_")
        payload = build_voice_payload(cname, confidence_pct=None)
        for lang, voice_name in NEURAL_VOICES.items():
            lang_dir = output_dir / lang
            lang_dir.mkdir(parents=True, exist_ok=True)
            out_path = lang_dir / f"{slug}.mp3"
            text = payload[lang]["spoken_native"]
            communicate = edge_tts.Communicate(text=text, voice=voice_name)
            await communicate.save(str(out_path))
            print(f"Generated {out_path.relative_to(output_dir.parent.parent)} ({out_path.stat().st_size} bytes)")
            count += 1
    return count


def main() -> None:
    total = asyncio.run(generate_all_voice_assets())
    print(f"Built {total} native audio files in {AUDIO_DIR}")


if __name__ == "__main__":
    main()
