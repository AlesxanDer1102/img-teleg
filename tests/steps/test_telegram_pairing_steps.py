"""Step definitions for tests/features/telegram_pairing.feature."""
import pytest
from pytest_bdd import given, when, then, scenarios, parsers

from bot.pairing import FilePairBuffer, UnsupportedFileError

scenarios("telegram_pairing.feature")

CHAT_ID = 42


@pytest.fixture
def state():
    return {"released": [], "rejected": []}


@given("an empty pairing buffer")
def given_buffer(state):
    state["buffer"] = FilePairBuffer()


@when(parsers.parse('"{filename}" arrives'))
def when_file_arrives(state, tmp_path, filename):
    path = tmp_path / filename
    path.write_bytes(b"x")
    try:
        pair = state["buffer"].offer(CHAT_ID, path)
    except UnsupportedFileError as exc:
        state["rejected"].append(exc)
        return
    if pair is not None:
        state["released"].append(pair)


@then(parsers.parse('a pair is released for "{stem}"'))
def then_pair_released(state, stem):
    stems = [p.stem for p in state["released"]]
    assert stem in stems, f"released: {stems}"


@then("no pair is released")
def then_no_pair(state):
    assert state["released"] == []


@then(parsers.parse('"{stem}" is still waiting'))
def then_still_waiting(state, stem):
    assert stem in state["buffer"].pending_stems(CHAT_ID)


@then("the file is rejected as unsupported")
def then_rejected(state):
    assert state["rejected"], "expected an UnsupportedFileError"
