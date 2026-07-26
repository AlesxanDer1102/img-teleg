"""Face detection and selective skin smoothing.

The detector is an adapter (mediapipe, imported lazily); the mask math is
pure and fully unit-tested without it.
"""
import logging
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MASK_FEATHER_RATIO = 0.02      # gaussian sigma as a fraction of the short side
BILATERAL_DIAMETER = 9
BILATERAL_SIGMA_COLOR = 75 / 255   # the plan's 8-bit sigma, in float units
BILATERAL_SIGMA_SPACE = 15

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "blaze_face_short_range.tflite"


class MediapipeFaceDetector:
    """FaceDetector adapter over the mediapipe Tasks vision API.

    The legacy `mp.solutions.face_detection` API the plan was written against
    no longer exists in mediapipe 0.10.30+. The Tasks API replaced it and
    needs an explicit model asset — see scripts/fetch_models.py.
    """

    def __init__(self, model_path: Path | str | None = None,
                 min_confidence: float = 0.5):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._min_confidence = min_confidence

    @property
    def available(self) -> bool:
        return self.model_path.exists()

    def detect(self, img_uint8: np.ndarray) -> list[dict]:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            min_detection_confidence=self._min_confidence,
        )

        height, width = img_uint8.shape[:2]
        with vision.FaceDetector.create_from_options(options) as detector:
            frame = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=np.ascontiguousarray(img_uint8, dtype=np.uint8))
            result = detector.detect(frame)

        faces = []
        for detection in result.detections or []:
            box = detection.bounding_box
            faces.append({
                "x": box.origin_x / width,
                "y": box.origin_y / height,
                "w": box.width / width,
                "h": box.height / height,
                "confidence": detection.categories[0].score if detection.categories else 1.0,
            })
        return faces


class NullFaceDetector:
    """No faces, no crash. Crops stay centred and skin smoothing is skipped."""

    def detect(self, img_uint8: np.ndarray) -> list[dict]:
        return []


def default_face_detector(model_path: Path | str | None = None):
    """Mediapipe when its model asset is present, otherwise degrade quietly.

    A missing model must never take the whole edit down — losing face-aware
    cropping is a far smaller cost than losing the photo.
    """
    detector = MediapipeFaceDetector(model_path)
    if detector.available:
        return detector

    logger.warning(
        "face model not found at %s — running without face detection. "
        "Run: python scripts/fetch_models.py", detector.model_path
    )
    return NullFaceDetector()


def detect_faces(img_uint8: np.ndarray, detector=None) -> list[dict]:
    return (detector or default_face_detector()).detect(img_uint8)


def build_skin_mask(image_or_shape, faces: Sequence[dict]) -> np.ndarray:
    """Feathered 0-1 mask over the detected face ovals.

    Accepts an image or a plain shape tuple — only the dimensions matter, and
    that keeps the tests free of dummy pixel buffers.
    """
    shape = getattr(image_or_shape, "shape", image_or_shape)
    h, w = int(shape[0]), int(shape[1])
    mask = np.zeros((h, w), dtype=np.float32)

    for face in faces:
        centre_x = (float(face["x"]) + float(face["w"]) / 2.0) * w
        centre_y = (float(face["y"]) + float(face["h"]) / 2.0) * h
        if not (0 <= centre_x <= w and 0 <= centre_y <= h):
            continue  # a box outside the frame contributes nothing

        axis_x = max(1, int(float(face["w"]) * w / 2.0))
        axis_y = max(1, int(float(face["h"]) * h / 2.0))
        cv2.ellipse(mask, center=(int(centre_x), int(centre_y)),
                    axes=(axis_x, axis_y), angle=0, startAngle=0, endAngle=360,
                    color=1.0, thickness=-1)

    if mask.max() == 0.0:
        return mask

    sigma = max(1.0, min(h, w) * MASK_FEATHER_RATIO)
    return np.clip(cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma), 0.0, 1.0)


def apply_skin_smoothing(img: np.ndarray, mask: np.ndarray, amount: float) -> np.ndarray:
    """Blend an edge-preserving smooth of the image through the face mask."""
    if amount <= 0.0:
        return img

    source = np.ascontiguousarray(img, dtype=np.float32)
    smoothed = cv2.bilateralFilter(source, d=BILATERAL_DIAMETER,
                                   sigmaColor=BILATERAL_SIGMA_COLOR,
                                   sigmaSpace=BILATERAL_SIGMA_SPACE)

    weight = (mask[..., None] * amount).astype(np.float32)
    return np.clip(source * (1.0 - weight) + smoothed * weight, 0.0, 1.0)
