"""One-command launcher for AgroVision AI Plant Disease Image Classification Website."""

from __future__ import annotations

import argparse
import os

from backend.app import serve


def main() -> None:
    parser = argparse.ArgumentParser(description="Start AgroVision AI Plant Disease Classification Website.")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--open-browser", action="store_true", help="Open web UI automatically once server is listening.")
    args = parser.parse_args()

    print("Loading PyTorch PlantDiseaseNet model (this takes ~5-15s on first start)...", flush=True)
    serve(host=args.host, port=args.port, open_browser=args.open_browser)


if __name__ == "__main__":
    main()
