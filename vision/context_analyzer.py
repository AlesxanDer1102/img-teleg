"""Context analysis: semantic reading by Claude + deterministic image stats.

The two halves are deliberately separate. The statistics are pure and always
available; the semantic reading is a network call behind an adapter.
"""
import base64
import logging
import os
from pathlib import Path

import numpy as np
from PIL import Image

from llm_parsing import JSONExtractionError, extract_json, response_text

logger = logging.getLogger(__name__)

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


class BaseSceneClassifier:
    """Everything about classifying a photo except the network call itself.

    Reading the file, encoding it, accounting for the tokens, parsing the
    answer and pinning the scene label are identical whoever serves the model.
    A provider adapter supplies `_ask_vision` and nothing else — which is also
    what makes a model comparison meaningful, since every candidate is then
    measured on the same prompt and the same post-processing.
    """

    VISION_MAX_TOKENS = 500

    def __init__(self, model: str, usage=None):
        self._model = model
        self._usage = usage

    def classify(self, jpeg_path: Path | str) -> dict:
        jpeg_path = Path(jpeg_path)
        media_type = MEDIA_TYPES.get(jpeg_path.suffix.lower(), "image/jpeg")
        encoded = base64.b64encode(jpeg_path.read_bytes()).decode("utf-8")

        response = self._ask_vision(encoded, media_type)

        # Recorded before parsing: a malformed answer still cost tokens, and
        # leaving it out of the total is how a bill goes unexplained.
        if self._usage is not None:
            self._usage.record("vision", self._model, getattr(response, "usage", None))

        try:
            context = extract_json(response_text(response))
        except JSONExtractionError as exc:
            raise VisionError(str(exc)) from exc

        return normalise_context(context)

    def _ask_vision(self, encoded: str, media_type: str):
        """Send the image and return the raw provider response."""
        raise NotImplementedError


class ClaudeSceneClassifier(BaseSceneClassifier):
    """SceneClassifier adapter backed by Claude vision."""

    def __init__(self, client=None, model: str = DEFAULT_MODEL, usage=None):
        super().__init__(model, usage)
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        return self._client

    def _ask_vision(self, encoded: str, media_type: str):
        return self.client.messages.create(
            model=self._model,
            max_tokens=self.VISION_MAX_TOKENS,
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


def normalise_context(context: dict) -> dict:
    """Pin down the one field the pipeline actually branches on: `scene`.

    A hallucinated label like "bodegon submarino" has no entry in the range
    table, so it is mapped onto the safest generic profile instead.

    The fallback is logged because it is otherwise invisible: an unrecognised
    label silently costs the recipe its scene-specific clamps *and* its style
    shortlist, and the photo still comes out looking fine enough that nobody
    goes looking. It is also the first thing to check when swapping in a
    cheaper vision model.
    """
    context = dict(context)
    scene = str(context.get("scene", "")).strip().lower()
    if scene not in KNOWN_SCENES:
        logger.warning("unknown scene label %r; falling back to %r",
                       scene, DEFAULT_SCENE)
        scene = DEFAULT_SCENE
    context["scene"] = scene
    context["faces_present"] = bool(context.get("faces_present", False))
    return context
