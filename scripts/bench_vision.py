"""Compare vision models on the one field the pipeline branches on: `scene`.

Why this bench can be trusted and the recipe one cannot: `scene` is a discrete
label out of eight, so agreement is a number, not an opinion. And it is worth
measuring precisely because getting it wrong is *silent* — an off label costs
the recipe its scene-specific clamps and its style shortlist, and the photo
still comes out looking plausible.

    python scripts/bench_vision.py --photos ./bench/photos \
        --models google/gemini-3.1-flash-lite google/gemini-3.5-flash-lite \
        --baseline anthropic/claude-sonnet-5

Costs real money on every model listed. Use your own photos, not a client's:
this runs against OpenRouter, which forwards to a provider you have not
necessarily agreed data terms with.
"""
import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

# Only the bot loaded the .env before, so a key that worked there raised a
# bare KeyError here. Anchored to the project root: a bench is run from
# wherever, and dotenv's default search starts at the caller's directory.
load_dotenv(PROJECT_ROOT / ".env")

from openrouter import OpenRouterSceneClassifier  # noqa: E402
from usage import UsageLog  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

# The fields worth comparing. `scene` first: it is the only one that changes
# clamping ranges and the look shortlist. The rest are context for the prompt.
COMPARED = ("scene", "lighting", "mood_hint", "faces_present")


class _FallbackCounter(logging.Handler):
    """Counts the silent-fallback warning `normalise_context` emits.

    A model that answers "portrait" instead of "retrato" scores as a
    disagreement anyway, but this separates *wrong label* from *label outside
    the vocabulary*, which are different problems with different fixes.
    """

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.count = 0

    def emit(self, record):
        if "unknown scene label" in record.getMessage():
            self.count += 1


def classify_all(model: str, photos: list[Path], reasoning: dict | None):
    """Run one model over every photo, tolerating per-photo failures."""
    log = UsageLog()
    classifier = OpenRouterSceneClassifier(model=model, usage=log,
                                           reasoning=reasoning)

    counter = _FallbackCounter()
    vision_logger = logging.getLogger("vision.context_analyzer")
    vision_logger.addHandler(counter)

    results, failures, elapsed = {}, [], 0.0
    try:
        for photo in photos:
            started = time.perf_counter()
            try:
                results[photo.name] = classifier.classify(photo)
            except Exception as exc:  # noqa: BLE001 - one bad photo must not end the run
                failures.append((photo.name, f"{type(exc).__name__}: {exc}"))
            elapsed += time.perf_counter() - started
    finally:
        vision_logger.removeHandler(counter)

    return {
        "model": model,
        "results": results,
        "failures": failures,
        "unknown_labels": counter.count,
        "cost_usd": log.cost_usd,
        "input_tokens": log.input_tokens,
        "output_tokens": log.output_tokens,
        "seconds_per_photo": elapsed / len(photos) if photos else 0.0,
    }


def agreement(candidate: dict, baseline: dict) -> dict[str, float]:
    """Share of photos where each compared field matches the baseline.

    Only photos both models answered are counted; a failure is reported
    separately rather than silently scoring as a disagreement.
    """
    shared = sorted(set(candidate["results"]) & set(baseline["results"]))
    if not shared:
        return {field: 0.0 for field in COMPARED}

    return {
        field: sum(
            candidate["results"][name].get(field) == baseline["results"][name].get(field)
            for name in shared
        ) / len(shared)
        for field in COMPARED
    }


def scene_confusion(candidate: dict, baseline: dict) -> Counter:
    """Which baseline scene turned into which candidate scene, when they differ."""
    shared = sorted(set(candidate["results"]) & set(baseline["results"]))
    return Counter(
        f"{baseline['results'][name].get('scene')} -> {candidate['results'][name].get('scene')}"
        for name in shared
        if baseline["results"][name].get("scene") != candidate["results"][name].get("scene")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, required=True,
                        help="directory of images to classify")
    parser.add_argument("--models", nargs="+", required=True,
                        help="OpenRouter model ids to compare")
    parser.add_argument("--baseline", default="anthropic/claude-sonnet-5",
                        help="model whose answers count as ground truth")
    parser.add_argument("--reasoning", default=None,
                        help='JSON passed through as OpenRouter\'s reasoning '
                             'control, e.g. \'{"max_tokens": 0}\'')
    parser.add_argument("--out", type=Path,
                        default=PROJECT_ROOT / "outputs" / "bench_vision.json")
    args = parser.parse_args()

    photos = sorted(p for p in args.photos.iterdir()
                    if p.suffix.lower() in IMAGE_SUFFIXES)
    if not photos:
        print(f"no images in {args.photos}", file=sys.stderr)
        return 1

    reasoning = json.loads(args.reasoning) if args.reasoning else None
    models = [args.baseline] + [m for m in args.models if m != args.baseline]

    print(f"{len(photos)} photos x {len(models)} models\n")
    runs = {}
    for model in models:
        print(f"  running {model} ...", flush=True)
        runs[model] = classify_all(model, photos, reasoning)

    baseline = runs[args.baseline]
    print(f"\nbaseline: {args.baseline}\n")
    header = (f"{'model':<34}{'scene':>8}{'light':>8}{'mood':>8}"
              f"{'faces':>8}{'unk':>6}{'fail':>6}{'USD':>10}{'s/foto':>9}")
    print(header)
    print("-" * len(header))

    for model, run in runs.items():
        scores = agreement(run, baseline)
        print(f"{model:<34}"
              f"{scores['scene']:>7.0%}{scores['lighting']:>8.0%}"
              f"{scores['mood_hint']:>8.0%}{scores['faces_present']:>8.0%}"
              f"{run['unknown_labels']:>6}{len(run['failures']):>6}"
              f"{run['cost_usd']:>10.4f}{run['seconds_per_photo']:>9.2f}")

    for model, run in runs.items():
        if model == args.baseline:
            continue
        confusion = scene_confusion(run, baseline)
        if confusion:
            print(f"\n{model} — where the scene changed:")
            for change, times in confusion.most_common():
                print(f"    {change}  x{times}")
        for name, error in run["failures"]:
            print(f"    FAILED {name}: {error}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(runs, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\nfull answers written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
