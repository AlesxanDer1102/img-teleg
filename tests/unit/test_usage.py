"""Token accounting: what one photo cost, and never breaking the edit."""
import json
from types import SimpleNamespace

from usage import CACHE_READ_MULTIPLIER, PRICES, Call, UsageLog


def _usage(input_tokens=0, output_tokens=0, cache_read=0, cache_write=0):
    """The shape the SDK returns."""
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
    )


def test_a_call_totals_every_kind_of_token():
    call = Call("recipe", "claude-sonnet-5", input_tokens=100,
                output_tokens=50, cache_read=10, cache_write=5)
    assert call.total_tokens == 165


def test_cost_uses_the_price_of_the_model_that_ran():
    sonnet = Call("recipe", "claude-sonnet-5", input_tokens=1_000_000)
    opus = Call("recipe", "claude-opus-5", input_tokens=1_000_000)

    assert sonnet.cost_usd == PRICES["claude-sonnet-5"]["input"]
    assert opus.cost_usd == PRICES["claude-opus-5"]["input"]
    assert opus.cost_usd > sonnet.cost_usd


def test_an_unknown_model_still_produces_a_number():
    """A model we have no price for must not make the total vanish."""
    assert Call("recipe", "claude-futuro-9", input_tokens=1_000_000).cost_usd > 0


def test_cached_input_is_billed_at_a_fraction():
    fresh = Call("recipe", "claude-sonnet-5", input_tokens=1_000_000)
    cached = Call("recipe", "claude-sonnet-5", cache_read=1_000_000)

    assert cached.cost_usd == fresh.cost_usd * CACHE_READ_MULTIPLIER


def test_a_log_adds_up_across_calls():
    log = UsageLog()
    log.record("vision", "claude-sonnet-5", _usage(2000, 300))
    log.record("recipe", "claude-sonnet-5", _usage(1500, 900))

    assert log.input_tokens == 3500
    assert log.output_tokens == 1200
    assert log.total_tokens == 4700
    assert log.by_label() == {"vision": 2300, "recipe": 2400}


def test_a_response_without_usage_is_skipped_not_crashed():
    """The fake client in the test suite has no usage; neither may this break."""
    log = UsageLog()
    assert log.record("vision", "claude-sonnet-5", None) is None
    assert log.calls == []
    assert log.total_tokens == 0


def test_a_partial_usage_object_reads_what_is_there():
    log = UsageLog()
    log.record("recipe", "claude-sonnet-5", SimpleNamespace(input_tokens=10))

    assert log.total_tokens == 10


def test_the_summary_names_each_stage():
    log = UsageLog()
    log.record("vision", "claude-sonnet-5", _usage(2000, 300))
    log.record("adjust", "claude-sonnet-5", _usage(500, 200))

    summary = log.summary()
    assert "vision" in summary and "adjust" in summary and "US$" in summary


def test_an_empty_log_says_so_instead_of_reporting_zero_cost():
    assert "sin llamadas" in UsageLog().summary()


def test_persist_writes_one_json_line_per_photo(tmp_path):
    target = tmp_path / "usage.jsonl"
    log = UsageLog()
    log.record("vision", "claude-sonnet-5", _usage(2000, 300))
    log.persist(target, session_id="abc123", photo="foto.jpg", variants=6)

    log.persist(target, session_id="def456", photo="otra.jpg", variants=6)

    lines = target.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    first = json.loads(lines[0])
    assert first["session_id"] == "abc123"
    assert first["photo"] == "foto.jpg"
    assert first["variants"] == 6
    assert first["total_tokens"] == 2300
    assert first["at"].endswith("+00:00")


def test_persist_skips_an_empty_log(tmp_path):
    target = tmp_path / "usage.jsonl"
    UsageLog().persist(target, session_id="vacio")
    assert not target.exists()


def test_persist_never_raises_on_an_unwritable_path(tmp_path):
    """Accounting must never be the thing that kills an edit."""
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    log = UsageLog()
    log.record("vision", "claude-sonnet-5", _usage(10, 10))
    log.persist(blocker / "nested" / "usage.jsonl")  # must not raise
