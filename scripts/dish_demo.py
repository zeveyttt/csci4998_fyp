"""Demonstrate composite-dish nutrition via RAG recipe decomposition.

Usage:
    python scripts/dish_demo.py fried_rice
    python scripts/dish_demo.py tomato_egg
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import USDA_DIR, VECTOR_INDEX_DIR
from src.dish import DishDB, resolve_dish
from src.nutrition import NutritionDB
from src.rag import CharNGramEmbedder, USDAKnowledgeBase


def load_kb() -> USDAKnowledgeBase:
    if (VECTOR_INDEX_DIR / "vectors.npy").exists():
        return USDAKnowledgeBase.load(VECTOR_INDEX_DIR)
    return USDAKnowledgeBase.build(
        USDA_DIR / "food.csv",
        USDA_DIR / "food_nutrient.csv",
        USDA_DIR / "nutrient.csv",
        embedder=CharNGramEmbedder(),
        save_dir=VECTOR_INDEX_DIR,
    )


def main(argv) -> int:
    dish_name = argv[0] if argv else "fried_rice"
    kb = load_kb()
    result = resolve_dish(dish_name, DishDB(), NutritionDB(), kb)

    print(f"dish: {result['dish']} ({result['name_zh']})  recipe {result['recipe_grams']}g")
    for ing in result["ingredients"]:
        desc = ing["description"] or "?"
        p = ing["per_100g"]
        print(f"  {ing['name']:10s} {ing['grams']:6.1f}g | {desc} "
              f"| {p['kcal']:.0f} kcal/100g")
    p = result["per_100g"]
    print(f"per 100g dish -> kcal {p['kcal']}, protein {p['protein_g']}g, "
          f"carbs {p['carbs_g']}g, fat {p['fat_g']}g")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
