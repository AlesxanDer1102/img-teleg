"""The JPEG-only escape hatch: what happens when the DNG never arrives."""
from pathlib import Path

from bot.pairing import FilePairBuffer

CHAT = 42


def test_lone_jpeg_can_be_claimed_once_its_dng_gives_up():
    buffer = FilePairBuffer()
    assert buffer.offer(CHAT, Path("/in/IMG_1.jpg")) is None

    assert buffer.take_solo_jpeg(CHAT, "IMG_1") == Path("/in/IMG_1.jpg")
    # Claiming removes it, so a late DNG cannot resurrect a half pair.
    assert buffer.take_solo_jpeg(CHAT, "IMG_1") is None
    assert buffer.pending_stems(CHAT) == set()


def test_a_completed_pair_leaves_nothing_to_claim():
    """Guards the race: the DNG lands before the timer fires."""
    buffer = FilePairBuffer()
    buffer.offer(CHAT, Path("/in/IMG_2.jpg"))
    pair = buffer.offer(CHAT, Path("/in/IMG_2.dng"))

    assert pair is not None
    assert buffer.take_solo_jpeg(CHAT, "IMG_2") is None


def test_a_lone_dng_is_not_claimable():
    """A RAW alone is useless — the vision model cannot read a DNG."""
    buffer = FilePairBuffer()
    buffer.offer(CHAT, Path("/in/IMG_3.dng"))

    assert buffer.take_solo_jpeg(CHAT, "IMG_3") is None
    assert buffer.pending_stems(CHAT) == {"IMG_3"}


def test_claiming_is_scoped_to_the_chat_and_the_stem():
    buffer = FilePairBuffer()
    buffer.offer(CHAT, Path("/in/IMG_4.jpg"))

    assert buffer.take_solo_jpeg(999, "IMG_4") is None
    assert buffer.take_solo_jpeg(CHAT, "OTHER") is None
    assert buffer.take_solo_jpeg(CHAT, "IMG_4") == Path("/in/IMG_4.jpg")
