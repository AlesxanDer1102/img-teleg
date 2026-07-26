"""Ports: the contracts the orchestrator depends on.

The orchestrator never imports anthropic, rawpy or mediapipe. It talks to
these protocols, and the concrete adapters are injected through AgentDeps.
That is what lets the whole decision layer be tested without a network call,
a native decoder or an API key.
"""
from pathlib import Path
from typing import Protocol, TypedDict

import numpy as np


class Face(TypedDict):
    """A detected face in relative (0-1) coordinates of the source frame."""
    x: float
    y: float
    w: float
    h: float
    confidence: float


class SceneClassifier(Protocol):
    def classify(self, jpeg_path: Path) -> dict:
        """Semantic reading of the reference JPEG (scene, lighting, mood)."""


class RecipeGenerator(Protocol):
    def generate(self, context: dict, n_variants: int,
                 brief: str | None = None) -> dict:
        """Propose N validated, editorially distinct variants for a context.

        `brief` is the user's own words about what they want, when they gave
        any; the proposals should aim at it rather than ignore it.
        """

    def adjust(self, variant: dict, instruction: str, scene: str) -> dict:
        """Refine one validated variant from a plain-language instruction."""


class RawDecoder(Protocol):
    def decode(self, dng_path: Path) -> np.ndarray:
        """Decode a DNG to float32 RGB in [0, 1]."""


class FaceDetector(Protocol):
    def detect(self, img_uint8: np.ndarray) -> list[Face]:
        """Locate faces in an 8-bit RGB frame."""
