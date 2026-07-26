"""Download the face detection model asset required by mediapipe Tasks.

Run once after `pip install -r requirements.txt`:

    python scripts/fetch_models.py

Without it the pipeline still runs, but with face detection disabled: crops
are centred instead of face-aware, and skin smoothing is skipped.
"""
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

MODELS = {
    "blaze_face_short_range.tflite": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    ),
}


def fetch(name: str, url: str) -> Path:
    target = MODELS_DIR / name
    if target.exists():
        print(f"= {name} already present ({target.stat().st_size} bytes)")
        return target

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"> downloading {name} ...")
    urllib.request.urlretrieve(url, target)
    print(f"+ {name} ({target.stat().st_size} bytes)")
    return target


def main() -> int:
    for name, url in MODELS.items():
        try:
            fetch(name, url)
        except Exception as exc:
            print(f"! could not download {name}: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
