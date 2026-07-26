"""Context analysis: semantic reading by Claude + deterministic image stats.

The two halves are deliberately separate. The statistics are pure and always
available; the semantic reading is a network call behind an adapter.
"""
import base64
import os
from pathlib import Path

import numpy as np
from PIL import Image

from llm_parsing import JSONExtractionError, extract_json, response_text

DEFAULT_MODEL = "claude-sonnet-5"
DEFAULT_SCENE = "urbano"

# Must stay in sync with the keys of `by_scene` in config/recipe_ranges.yaml:
# an unknown label would silently fall back to global ranges only.
KNOWN_SCENES = frozenset({
    "retrato", "paisaje", "urbano", "producto",
    "comida", "evento", "macro", "nocturna",
})

MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

CONTEXT_PROMPT = """Analiza esta foto y responde SOLO con un JSON (sin texto adicional,
sin markdown) con esta estructura exacta:

{
  "scene": "retrato|paisaje|urbano|producto|comida|evento|macro|nocturna",
  "lighting": "golden_hour|luz_dura|interior|contraluz|nocturna",
  "mood_hint": "profesional|lifestyle|dramatico|minimalista",
  "faces_present": true|false,
  "dominant_elements": ["..."],
  "notes": "observacion breve relevante para edicion"
}"""


class VisionError(RuntimeError):
    """The vision model did not return a usable context object."""


class ClaudeSceneClassifier:
    """SceneClassifier adapter backed by Claude vision."""

    def __init__(self, client=None, model: str = DEFAULT_MODEL, usage=None):
        self._client = client
        self._model = model
        self._usage = usage

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        return self._client

    def classify(self, jpeg_path: Path | str) -> dict:
        jpeg_path = Path(jpeg_path)
        media_type = MEDIA_TYPES.get(jpeg_path.suffix.lower(), "image/jpeg")
        encoded = base64.b64encode(jpeg_path.read_bytes()).decode("utf-8")

        response = self.client.messages.create(
            model=self._model,
            max_tokens=500,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {
                        "type": "base64", "media_type": media_type, "data": encoded,
                    }},
                    {"type": "text", "text": CONTEXT_PROMPT},
                ],
            }],
        )

        # Recorded before parsing: a malformed answer still cost tokens, and
        # leaving it out of the total is how a bill goes unexplained.
        if self._usage is not None:
            self._usage.record("vision", self._model, getattr(response, "usage", None))

        try:
            context = extract_json(response_text(response))
        except JSONExtractionError as exc:
            raise VisionError(str(exc)) from exc

        return _normalise(context)


def compute_technical_stats(jpeg_path: Path | str) -> dict:
    """Deterministic exposure, clipping and contrast measurements."""
    with Image.open(jpeg_path) as handle:
        img = np.asarray(handle.convert("RGB"), dtype=np.float32) / 255.0

    luminance = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]

    return {
        "exposure_mean": float(luminance.mean()),
        "clipping_highlights": float((luminance > 0.98).mean()),
        "clipping_shadows": float((luminance < 0.02).mean()),
        "contrast_std": float(luminance.std()),
    }


def analyze(jpeg_path: Path | str, classifier=None) -> dict:
    """Entry point: semantic context merged with technical statistics."""
    classifier = classifier or ClaudeSceneClassifier()
    context = classifier.classify(jpeg_path)
    context["stats"] = compute_technical_stats(jpeg_path)
    return context


def _normalise(context: dict) -> dict:
    """Pin down the one field the pipeline actually branches on: `scene`.

    A hallucinated label like "bodegon submarino" has no entry in the range
    table, so it is mapped onto the safest generic profile instead.
    """
    context = dict(context)
    scene = str(context.get("scene", "")).strip().lower()
    context["scene"] = scene if scene in KNOWN_SCENES else DEFAULT_SCENE
    context["faces_present"] = bool(context.get("faces_present", False))
    return context
