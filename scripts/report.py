"""End-to-end report: measure intake, retrieve nutrition, generate a report.

Usage:
    python scripts/report.py <before.jpg> <after.jpg> [manual|auto] [--question "..."]
"""

import json
import sys
from pathlib import Path

# Traditional-Chinese Windows consoles default to cp950, which cannot encode the
# emoji/Chinese used in the report. Force UTF-8 on stdout (errors="replace" keeps
# the script alive even on a console that still cannot render the glyphs).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import OUTPUT_DIR
from src.meal_session import MealSessionPipeline
from src.report import DietaryReportGenerator

USAGE = ("Usage: python scripts/report.py <before.jpg> <after.jpg> "
         "[manual|auto] [--question \"...\"] [--dish <name>] [--llm-correct]")


def main(argv) -> int:
    if len(argv) < 2:
        print(USAGE)
        return 2

    before, after = argv[0], argv[1]
    rest = argv[2:]
    question = None
    dish_name = None
    coin_mode = "manual"
    llm_correct = False

    if "--question" in rest:
        i = rest.index("--question")
        if i + 1 < len(rest):
            question = rest[i + 1]
            rest = rest[:i] + rest[i + 2:]
        else:
            print(USAGE)
            return 2
    if "--dish" in rest:
        i = rest.index("--dish")
        if i + 1 < len(rest):
            dish_name = rest[i + 1]
            rest = rest[:i] + rest[i + 2:]
        else:
            print(USAGE)
            return 2
    if "--llm-correct" in rest:
        llm_correct = True
        rest.remove("--llm-correct")
    for token in rest:
        if token in ("manual", "auto"):
            coin_mode = token

    print("Measuring intake from before/after images ...")
    pipeline = MealSessionPipeline(coin_mode=coin_mode)
    meal = pipeline.run(before, after)
    print(f"INTAKE: {meal['total_intake_calories']:.1f} kcal")

    print("Retrieving nutrition facts and generating report ...")
    report = DietaryReportGenerator().generate(
        meal, user_question=question, dish_name=dish_name,
        llm_correct=llm_correct, image_paths=[before, after],
    )
    print("\n" + report["markdown"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "report.md").write_text(report["markdown"], encoding="utf-8")
    (OUTPUT_DIR / "report.json").write_text(
        json.dumps(report["json"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved: {OUTPUT_DIR / 'report.md'}, {OUTPUT_DIR / 'report.json'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}")
        sys.exit(1)
