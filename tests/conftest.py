"""Shared fixtures and test doubles for the whole suite.

Every adapter that touches the network, the filesystem or a native decoder has
a fake here. Domain tests never reach outside the process.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTS_ROOT = Path(__file__).resolve().parent
for _entry in (str(PROJECT_ROOT), str(TESTS_ROOT)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)


# --------------------------------------------------------------------------
# Image fixtures
# --------------------------------------------------------------------------

@pytest.fixture
def gradient_rgb():
    """A 64x64 float32 RGB image with a horizontal luminance gradient."""
    x = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    plane = np.tile(x, (64, 1))
    return np.stack([plane, plane * 0.6, plane * 0.3], axis=-1)


@pytest.fixture
def flat_gray():
    """A 32x32 mid-gray image: zero saturation, predictable luminance."""
    return np.full((32, 32, 3), 0.5, dtype=np.float32)


@pytest.fixture
def sample_jpeg(tmp_path, gradient_rgb):
    """A real JPEG on disk, for anything that reads pixels from a file."""
    path = tmp_path / "sample.jpg"
    Image.fromarray((gradient_rgb * 255).astype(np.uint8)).save(path, "JPEG", quality=95)
    return path


# --------------------------------------------------------------------------
# LLM test doubles
# --------------------------------------------------------------------------

class _FakeContentBlock:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class _FakeResponse:
    """Mirrors the fields the adapters actually read off a real response.

    `stop_reason` is one of them. Leaving it off once let a truncated answer
    reach the JSON parser and surface as "empty model answer" — a double that
    only models the happy shape hides exactly the failures worth catching.
    """

    def __init__(self, text, stop_reason="end_turn"):
        self.content = [_FakeContentBlock(text)]
        self.stop_reason = stop_reason


class _FakeMessages:
    def __init__(self, owner):
        self._owner = owner

    def create(self, **kwargs):
        self._owner.calls.append(kwargs)
        index = len(self._owner.calls) - 1
        return _FakeResponse(
            self._owner.responses[min(index, len(self._owner.responses) - 1)],
            self._owner.stop_reason_for(index),
        )


class FakeAnthropicClient:
    """Stands in for `anthropic.Anthropic`. Records calls, replays canned text.

    The nth call replays the nth canned response; once exhausted the last one
    repeats, so a test only has to declare the answers it cares about.
    """

    def __init__(self, responses, stop_reason="end_turn"):
        self.responses = list(responses)
        # A sequence replays per call, like `responses`, so a test can model a
        # truncated answer followed by a good one. A bare string applies to all.
        self.stop_reasons = ([stop_reason] if isinstance(stop_reason, str)
                             else list(stop_reason))
        self.calls = []
        self.messages = _FakeMessages(self)

    def stop_reason_for(self, index: int) -> str:
        return self.stop_reasons[min(index, len(self.stop_reasons) - 1)]

    @property
    def call_count(self):
        return len(self.calls)


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content, finish_reason):
        self.message = _FakeMessage(content)
        self.finish_reason = finish_reason


class _FakeChatResponse:
    """The OpenAI chat-completions shape, which is what OpenRouter returns.

    Deliberately a different object graph from `_FakeResponse`: the whole point
    of the parsing layer is that these two shapes reach the same domain code,
    and a double that mirrored the Anthropic one would test nothing.
    """

    def __init__(self, content, finish_reason="stop"):
        self.choices = [_FakeChoice(content, finish_reason)]


class _FakeCompletions:
    def __init__(self, owner):
        self._owner = owner

    def create(self, **kwargs):
        self._owner.calls.append(kwargs)
        index = len(self._owner.calls) - 1
        return _FakeChatResponse(
            self._owner.responses[min(index, len(self._owner.responses) - 1)],
            self._owner.finish_reason_for(index),
        )


class _FakeChat:
    def __init__(self, owner):
        self.completions = _FakeCompletions(owner)


class FakeOpenRouterClient:
    """Stands in for the OpenAI SDK client pointed at OpenRouter."""

    def __init__(self, responses, finish_reason="stop"):
        self.responses = list(responses)
        self.finish_reasons = ([finish_reason] if isinstance(finish_reason, str)
                               else list(finish_reason))
        self.calls = []
        self.chat = _FakeChat(self)

    def finish_reason_for(self, index: int) -> str:
        return self.finish_reasons[min(index, len(self.finish_reasons) - 1)]

    @property
    def call_count(self):
        return len(self.calls)


@pytest.fixture
def context_json():
    return json.dumps({
        "scene": "retrato",
        "lighting": "golden_hour",
        "mood_hint": "lifestyle",
        "faces_present": True,
        "dominant_elements": ["persona", "campo"],
        "notes": "contraluz suave",
    })


@pytest.fixture
def recipe_json():
    def _variant(name, **overrides):
        base = {
            "name": name,
            "exposure": 0.1,
            "contrast": 0.1,
            "highlights": -0.1,
            "shadows": 0.1,
            "white_balance_kelvin": 5600,
            "saturation": 0.0,
            "vibrance": 0.1,
            "clarity": 0.1,
            "skin_smoothing": 0.2,
            "vignette": 0.0,
            "grain": 0.0,
            "rationale": "prueba",
        }
        base.update(overrides)
        return base

    return json.dumps({
        "variants": [
            _variant("natural"),
            _variant("editorial", contrast=0.3, clarity=0.3),
            _variant("calida", white_balance_kelvin=6800),
        ]
    })
