"""Matching the DNG and JPEG that Expert RAW sends as two separate documents.

DORMANT. The bot is JPEG-only for now — this phone writes JPEG XL compressed
DNGs that the bundled LibRaw cannot decode, so `telegram_bot.py` no longer
imports this module. It is kept, with its tests, because the RAW path is
expected back once that decoder question is settled; delete it if it isn't.

Pure logic, no Telegram types. Pairing by basename rather than by arrival
order means two photos sent back to back cannot be crossed.
"""
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

RAW_EXTENSIONS = frozenset({".dng"})
JPEG_EXTENSIONS = frozenset({".jpg", ".jpeg"})
MAX_PENDING_PER_CHAT = 20


class UnsupportedFileError(ValueError):
    """A document arrived that is neither a DNG nor a JPEG."""


@dataclass(frozen=True)
class FilePair:
    stem: str
    dng: Path
    jpeg: Path


class FilePairBuffer:
    """Holds half-arrived pairs per chat until the sibling shows up."""

    def __init__(self, max_pending: int = MAX_PENDING_PER_CHAT):
        self._pending: dict[int, OrderedDict[str, dict]] = {}
        self._max_pending = max_pending

    def offer(self, chat_id: int, path: Path | str) -> FilePair | None:
        """Register an incoming file; return the pair once it is complete."""
        path = Path(path)
        suffix = path.suffix.lower()

        if suffix in RAW_EXTENSIONS:
            role = "dng"
        elif suffix in JPEG_EXTENSIONS:
            role = "jpeg"
        else:
            raise UnsupportedFileError(
                f"unsupported file {path.name!r}: send the DNG and the JPEG as documents"
            )

        slots = self._pending.setdefault(chat_id, OrderedDict())
        slots.setdefault(path.stem, {})[role] = path

        if len(slots[path.stem]) == 2:
            complete = slots.pop(path.stem)
            return FilePair(stem=path.stem, dng=complete["dng"], jpeg=complete["jpeg"])

        # Bound the buffer: a photo whose sibling never arrives is dropped.
        while len(slots) > self._max_pending:
            slots.popitem(last=False)
        return None

    def take_solo_jpeg(self, chat_id: int, stem: str) -> Path | None:
        """Claim a JPEG whose DNG never arrived, removing it from the buffer.

        Returns None if the slot is gone (the pair completed) or holds only a
        DNG — a RAW on its own is not editable without its sibling, because the
        scene analysis needs an image a vision model can actually read.
        """
        slots = self._pending.get(chat_id)
        if not slots or stem not in slots:
            return None

        jpeg = slots[stem].get("jpeg")
        if jpeg is None:
            return None

        del slots[stem]
        return jpeg

    def pending_stems(self, chat_id: int) -> set[str]:
        return set(self._pending.get(chat_id, {}))

    def clear(self, chat_id: int) -> None:
        self._pending.pop(chat_id, None)
