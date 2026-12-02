"""Chatterbox TTS Extended: entry point. Run `python Chatter.py --help` for options.

The application code lives in the tts_extended package."""
# Must be imported first: it sets environment variables that tqdm and
# huggingface_hub read at import time, picks the device and adds the CUDA 12
# library paths that faster-whisper needs.
import tts_extended.runtime  # noqa: F401

import argparse

from tts_extended.models import get_or_load_model
from tts_extended.ui import main


try:
    get_or_load_model()
except Exception as e:
    print(f"CRITICAL: Failed to load model. Error: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Chatterbox-TTS Extended UI")
    parser.add_argument("--host", default=None, help="Host/IP to bind (e.g., 0.0.0.0 for all interfaces)")
    parser.add_argument("--port", type=int, default=None, help="Port to bind (e.g., 7860)")
    parser.add_argument("--share", action="store_true", help="Enable Gradio share link")
    parser.add_argument("--public", action="store_true",
                        help="Shortcut for --host 0.0.0.0 (bind all interfaces)")
    parser.add_argument("--no-console-progress", action="store_true",
                        help="Print no progress updates to the console (for Jupyter notebooks); "
                             "the web UI still shows progress")

    args = parser.parse_args()

    # --public is a convenience alias
    if args.public and not args.host:
        args.host = "0.0.0.0"

    main(server_name=args.host, server_port=args.port, share=args.share)
