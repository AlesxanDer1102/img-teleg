"""Defensive extraction of a JSON object from a free-form model answer.

Every LLM adapter in this project goes through here. The draft version relied
on `removeprefix("```json")`, which breaks the moment the model adds a line of
prose before the fence — and it does, sooner or later.
"""
import json
import re

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class JSONExtractionError(ValueError):
    """The model answer contained no usable JSON object."""


def response_text(response) -> str:
    """Join every text block of a Messages API response.

    `content[0]` is not reliably the answer. Extended-thinking models put a
    `ThinkingBlock` first, which has no `.text` at all, and tool blocks can be
    interleaved. Taking the first block raises AttributeError on exactly the
    models this project targets.
    """
    blocks = getattr(response, "content", None) or []
    parts = [
        text
        for block in blocks
        if getattr(block, "type", "text") == "text"
        and isinstance(text := getattr(block, "text", None), str)
    ]
    return "\n".join(parts).strip()


def extract_json(text: str) -> dict:
    """Return the first JSON object found in `text`.

    Handles bare JSON, fenced JSON, and JSON embedded in prose. Anything that
    is not a JSON *object* (a bare list, malformed braces, empty text) raises
    JSONExtractionError so callers can turn it into a domain error.
    """
    if not isinstance(text, str) or not text.strip():
        raise JSONExtractionError("empty model answer")

    for candidate in _candidates(text.strip()):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    raise JSONExtractionError(f"no JSON object in model answer: {text[:200]!r}")


def _candidates(text: str):
    """Yield progressively more forgiving slices of the answer."""
    yield text

    fenced = _FENCE.search(text)
    if fenced:
        inner = fenced.group(1).strip()
        yield inner
        block = _first_object_block(inner)
        if block:
            yield block

    block = _first_object_block(text)
    if block:
        yield block


def _first_object_block(text: str) -> str | None:
    """Slice the first balanced `{...}` block, ignoring braces inside strings."""
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False

    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1]

    return None
