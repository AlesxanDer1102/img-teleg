"""Unit tests for vision/context_analyzer.py."""
import numpy as np
import pytest
from PIL import Image

from conftest import FakeAnthropicClient
from vision.context_analyzer import (
    ClaudeSceneClassifier,
    VisionError,
    analyze,
    compute_technical_stats,
)


def _write(tmp_path, array):
    path = tmp_path / "img.jpg"
    Image.fromarray((array * 255).astype(np.uint8)).save(path, "JPEG", quality=100)
    return path


def test_mean_exposure_of_a_mid_gray_frame(tmp_path):
    path = _write(tmp_path, np.full((32, 32, 3), 0.5, dtype=np.float32))
    stats = compute_technical_stats(path)
    assert stats["exposure_mean"] == pytest.approx(0.5, abs=0.02)
    assert stats["contrast_std"] == pytest.approx(0.0, abs=0.02)


def test_blown_highlights_are_reported(tmp_path):
    frame = np.ones((32, 32, 3), dtype=np.float32)
    frame[:16] = 0.0
    path = _write(tmp_path, frame)
    stats = compute_technical_stats(path)
    assert stats["clipping_highlights"] == pytest.approx(0.5, abs=0.05)
    assert stats["clipping_shadows"] == pytest.approx(0.5, abs=0.05)


def test_classifier_parses_a_plain_json_answer(sample_jpeg, context_json):
    classifier = ClaudeSceneClassifier(client=FakeAnthropicClient([context_json]))
    assert classifier.classify(sample_jpeg)["scene"] == "retrato"


def test_classifier_parses_a_fenced_answer(sample_jpeg, context_json):
    fenced = f"```json\n{context_json}\n```"
    classifier = ClaudeSceneClassifier(client=FakeAnthropicClient([fenced]))
    assert classifier.classify(sample_jpeg)["lighting"] == "golden_hour"


def test_an_unparseable_answer_becomes_a_vision_error(sample_jpeg):
    classifier = ClaudeSceneClassifier(client=FakeAnthropicClient(["lo siento..."]))
    with pytest.raises(VisionError):
        classifier.classify(sample_jpeg)


def test_an_unknown_scene_label_is_normalised(sample_jpeg):
    classifier = ClaudeSceneClassifier(
        client=FakeAnthropicClient(['{"scene": "bodegon submarino"}'])
    )
    assert classifier.classify(sample_jpeg)["scene"] == "urbano"


def test_analyze_merges_semantic_context_with_technical_stats(sample_jpeg, context_json):
    classifier = ClaudeSceneClassifier(client=FakeAnthropicClient([context_json]))
    result = analyze(sample_jpeg, classifier=classifier)
    assert result["scene"] == "retrato"
    assert "exposure_mean" in result["stats"]
