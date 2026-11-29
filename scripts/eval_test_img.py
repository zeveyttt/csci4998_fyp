"""Evaluate our pipeline on the 12 before/after test pairs vs weighed truth."""

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import OUTPUT_DIR
from src.meal_session import MealSessionPipeline

TEST_DIR = PROJECT_ROOT / "tests" / "with coin"

# (before, after, actual consumed grams)
PAIRS = [
    ("apple1-1.jpg", "apple1-4.jpg", 22.0),
    ("apple2-1.jpg", "apple2-3.jpg", 106.6),
    ("apple2-2.jpg", "apple2-4.jpg", 110.0),
    ("banana1-1.jpg", "banana1-3.jpg", 40.5),
    ("banana1-2.jpg", "banana1-4.jpg", 40.5),
    ("banana2-1.jpg", "banana2-3.jpg", 25.3),
    ("apple-slice1-1.jpg", "apple-slice1-2.jpg", 30.0),
    ("apple-slice1-1.jpg", "apple-slice1-3.jpg", 50.7),
    ("apple-slice1-2.jpg", "apple-slice1-4.jpg", 42.3),
    ("apple-banana1-1.jpg", "apple-banana1-2.jpg", 28.0),
    ("apple-banana1-1.jpg", "apple-banana1-3.jpg", 53.2),
    ("apple-banana2-1.jpg", "apple-banana2-2.jpg", 49.3),
    ("egg1.jpg", "egg2.jpg", 60.0),
    ("veg1.jpg", "veg2.jpg", 44.5),
    ("veg3.jpg", "veg4.jpg", 41.7),
    ("veg1.jpg", "veg4.jpg", 44.4),
    ("veg-egg.jpg", "veg-egg2.jpg", 30.1),
    ("veg-egg.jpg", "veg-egg3.jpg", 63.5),
    ("rice1.jpg", "rice2.jpg", 32.6),
    ("rice1.jpg", "rice3.jpg", 84.1),
    ("rice-egg1.jpg", "rice-egg3.jpg", 29.3),
    ("rice-egg1.jpg", "rice-egg4.jpg", 96.4),
    ("scrambled-egg1.jpg", "scrambled-eggs2.jpg", 24.6),
    ("egg-fried-rice1.jpg", "egg-fried-rice2.jpg", 96.3),
    ("egg-fried-rice1.jpg", "egg-fried-rice3.jpg", 96.3),
    ("egg-fried-rice1.jpg", "egg-fried-rice4.jpg", 163.7),
]


def main() -> int:
    pipeline = MealSessionPipeline(coin_mode="auto", rectify_max_width=2400)
    results = []
    errors = []

    print(f"{'pair':32s} {'actual g':>9s} {'est g':>9s} {'error':>8s}")
    print("-" * 62)
    for before_name, after_name, actual in PAIRS:
        before = TEST_DIR / before_name
        after = TEST_DIR / after_name
        try:
            res = pipeline.run(str(before), str(after))
            est = sum(float(it.get("intake_g", 0.0)) for it in res.get("items", []))
            error = (est - actual) / actual * 100
        except Exception as exc:
            est = None
            error = None
            print(f"{before_name+' -> '+after_name:32s} {actual:9.1f} {'SKIP':>9s} {str(exc)[:24]:>8s}")
            continue

        errors.append(abs(error))
        results.append({
            "pair": f"{before_name} -> {after_name}",
            "actual_g": actual,
            "estimated_g": round(est, 1),
            "error_pct": round(error, 1),
        })
        print(f"{before_name+' -> '+after_name:32s} {actual:9.1f} {est:9.1f} {error:+7.1f}%")

    if errors:
        mae = sum(errors) / len(errors)
        print("-" * 62)
        print(f"Mean absolute error: {mae:.1f}%  ({len(errors)}/{len(PAIRS)} pairs)")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "eval_test_img.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair", "actual_g", "estimated_g", "error_pct"])
        w.writeheader()
        w.writerows(results)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
