import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.meal_session import MealSessionPipeline


USAGE = "Usage: python scripts/run.py <before.jpg> <after.jpg> [manual|auto]"


def main(before_path, after_path, coin_mode="manual"):
    pipeline = MealSessionPipeline(coin_mode=coin_mode)
    result = pipeline.run(before_path, after_path)

    print("=" * 56)
    for item in result["items"]:
        print(f"{item['name']}: "
              f"{item['before_g']:.1f} g -> {item['after_g']:.1f} g  "
              f"(intake {item['intake_g']:.1f} g, "
              f"{item['intake_calories']:.1f} kcal)")
    print("-" * 56)
    print(f"Before: {result['before_total_calories']:.1f} kcal")
    print(f"After:  {result['after_total_calories']:.1f} kcal")
    print(f"INTAKE: {result['total_intake_calories']:.1f} kcal")
    print("=" * 56)

    if result["rectified"]:
        print(f"(de-tilted from {result['tilt_deg']:.1f} deg before measuring; "
              f"scale {result['pixels_per_cm']:.2f} px/cm)")
    else:
        print("(WARNING: at least one frame was not de-tilted -- areas are "
              "underestimated by cos(tilt))")

    return result


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) < 2:
        print(USAGE)
        sys.exit(2)

    before, after = args[0], args[1]
    mode = args[2] if len(args) > 2 else "manual"
    if mode not in ("manual", "auto"):
        print(f"Unknown coin mode {mode!r}.\n{USAGE}")
        sys.exit(2)

    try:
        main(before, after, mode)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}")
        sys.exit(1)
