"""Compare recipe models on cost, reliability and how much variety survives.

Read this before trusting the output: **this bench cannot tell you which model
has better taste.** Editorial quality is the product here, and no assertion
measures it. What it does measure is everything around taste — whether the
model returns usable JSON, whether it fills the variant slots, how many of its
variants survive the diversity filter, what it costs and how long it takes.

Use those numbers to shortlist, then look at the dumped recipes yourself, or
better, render them. A model that scores perfectly here and produces six
tasteful-but-identical looks will be caught by `survivors`, not by `valid`.

    python scripts/bench_recipe.py \
        --models anthropic/claude-sonnet-5 google/gemini-3.5-flash-lite \
        --contexts outputs/bench_vision.json --repeats 2

The `--reasoning` flag is the point of the whole exercise: thinking tokens are
the largest single line in the bill, so run it once without and once with a
budget of zero, and compare the `USD` column against the `survivors` one.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

# Only the bot loaded the .env before, so a key that worked there raised a
# bare KeyError here. Anchored to the project root: a bench is run from
# wherever, and dotenv's default search starts at the caller's directory.
load_dotenv(PROJECT_ROOT / ".env")

from openrouter import OpenRouterRecipeGenerator  # noqa: E402
from usage import UsageLog  # noqa: E402

# Stand-ins used when no real contexts are supplied. Deliberately spread across
# scenes, because the scene picks both the clamp table and the style shortlist:
# a model measured only on portraits tells you nothing about the rest.
FALLBACK_CONTEXTS = [
    {"scene": "retrato", "lighting": "golden_hour", "mood_hint": "lifestyle",
     "faces_present": True},
    {"scene": "paisaje", "lighting": "contraluz", "mood_hint": "dramatico",
     "faces_present": False},
    {"scene": "comida", "lighting": "interior", "mood_hint": "minimalista",
     "faces_present": False},
    {"scene": "nocturna", "lighting": "nocturna", "mood_hint": "dramatico",
     "faces_present": False},
]


def load_contexts(path: Path | None) -> list[dict]:
    """Reuse the contexts a real vision run produced, when there are any.

    Feeding the recipe bench with `bench_vision.py` output keeps the comparison
    honest end to end: these are contexts the pipeline actually generates, not
    ones written by hand to be easy.
    """
    if path is None:
        return FALLBACK_CONTEXTS

    runs = json.loads(path.read_text(encoding="utf-8"))
    baseline = next(iter(runs.values()))
    contexts = list(baseline.get("results", {}).values())
    return contexts or FALLBACK_CONTEXTS


def run_model(model: str, contexts: list[dict], n_variants: int, repeats: int,
              reasoning: dict | None) -> dict:
    log = UsageLog()
    generator = OpenRouterRecipeGenerator(model=model, usage=log,
                                          reasoning=reasoning)

    recipes, failures, latencies = [], [], []
    asked = 0

    for _ in range(repeats):
        for context in contexts:
            asked += 1
            started = time.perf_counter()
            try:
                recipe = generator.generate(context, n_variants)
            except Exception as exc:  # noqa: BLE001 - one refusal must not end the run
                failures.append(f"{context.get('scene')}: "
                                f"{type(exc).__name__}: {exc}")
                continue
            finally:
                latencies.append(time.perf_counter() - started)
            recipes.append({"context": context, "recipe": recipe})

    # `generate` already ran the diversity filter, so the variants that came
    # back are the ones that survived it. Fewer than asked means the model
    # produced look-alikes — the failure mode a cost table never shows.
    survivors = [len(entry["recipe"].get("variants", [])) for entry in recipes]

    return {
        "model": model,
        "asked": asked,
        "valid": len(recipes),
        "failures": failures,
        "survivors_mean": statistics.mean(survivors) if survivors else 0.0,
        "survivors_min": min(survivors) if survivors else 0,
        "cost_usd": log.cost_usd,
        "output_tokens": log.output_tokens,
        "seconds_mean": statistics.mean(latencies) if latencies else 0.0,
        "recipes": recipes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--contexts", type=Path, default=None,
                        help="bench_vision.json to reuse real contexts from")
    parser.add_argument("--variants", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=1,
                        help="runs per context; >1 exposes run-to-run variance")
    parser.add_argument("--reasoning", default=None,
                        help='JSON passed through as OpenRouter\'s reasoning '
                             'control, e.g. \'{"max_tokens": 0}\'')
    parser.add_argument("--out", type=Path,
                        default=PROJECT_ROOT / "outputs" / "bench_recipe.json")
    args = parser.parse_args()

    contexts = load_contexts(args.contexts)
    reasoning = json.loads(args.reasoning) if args.reasoning else None
    print(f"{len(contexts)} contexts x {args.repeats} repeats "
          f"x {len(args.models)} models, asking for {args.variants} variants\n")

    runs = {}
    for model in args.models:
        print(f"  running {model} ...", flush=True)
        runs[model] = run_model(model, contexts, args.variants, args.repeats,
                                reasoning)

    header = (f"{'model':<34}{'valid':>8}{'survivors':>11}{'min':>6}"
              f"{'out tok':>10}{'USD':>10}{'USD/foto':>10}{'s':>7}")
    print("\n" + header)
    print("-" * len(header))
    for model, run in runs.items():
        per_photo = run["cost_usd"] / run["valid"] if run["valid"] else 0.0
        print(f"{model:<34}"
              f"{run['valid']}/{run['asked']:<6}"
              f"{run['survivors_mean']:>11.1f}{run['survivors_min']:>6}"
              f"{run['output_tokens']:>10,}{run['cost_usd']:>10.4f}"
              f"{per_photo:>10.4f}{run['seconds_mean']:>7.1f}")

    for model, run in runs.items():
        for failure in run["failures"]:
            print(f"    FAILED {model} — {failure}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(runs, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\nrecipes written to {args.out} — read them before deciding.")
    print("`survivors` below the variant count means look-alikes were dropped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
