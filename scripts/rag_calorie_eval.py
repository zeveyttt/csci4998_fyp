"""Evaluate the RAG nutrition layer (calorie axis)."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import USDA_DIR, VECTOR_INDEX_DIR
from src.dish import DishDB, resolve_dish
from src.nutrition import NutritionDB
from src.rag import USDAKnowledgeBase

ENERGY_ID = 1008
PROTEIN_ID = 1003
CARBS_ID = 1005
FAT_ID = 1004


def macros(record):
    if not record:
        return {"kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}
    n = record.get("nutrients", {})

    def by_id(nid):
        e = n.get(nid)
        return float(e["amount"]) if e else None

    def by_name(name):
        for e in n.values():
            if e.get("name") == name:
                return float(e["amount"])
        return None

    kcal = by_id(ENERGY_ID) if by_id(ENERGY_ID) is not None else (by_name("Energy") or 0.0)
    protein = by_id(PROTEIN_ID) if by_id(PROTEIN_ID) is not None else (by_name("Protein") or 0.0)
    carbs = by_id(CARBS_ID) if by_id(CARBS_ID) is not None else (by_name("Carbohydrate, by difference") or 0.0)
    fat = by_id(FAT_ID) if by_id(FAT_ID) is not None else (by_name("Total lipid (fat)") or 0.0)
    return {"kcal": kcal, "protein_g": protein, "carbs_g": carbs, "fat_g": fat}


def load_kb():
    if (VECTOR_INDEX_DIR / "vectors.npy").exists():
        return USDAKnowledgeBase.load(VECTOR_INDEX_DIR)
    return USDAKnowledgeBase.build(
        USDA_DIR / "food.csv",
        USDA_DIR / "food_nutrient.csv",
        USDA_DIR / "nutrient.csv",
        save_dir=VECTOR_INDEX_DIR,
    )


def main() -> int:
    kb = load_kb()
    db = NutritionDB()

    print("== 1) in-table consistency (RAG fdc lookup vs yaml) ==")
    for name in ["apple", "banana", "egg", "rice", "tomato"]:
        info = db.get_by_name(name)
        rec = kb.lookup(info["usda_fdc_id"])
        kcal_rag = macros(rec)["kcal"]
        kcal_yaml = float(info["cal_per_gram"]) * 100.0
        desc = rec["description"] if rec else "?"
        print(f"  {name:8s} RAG {kcal_rag:6.1f} kcal/100g | yaml {kcal_yaml:6.1f} | {desc}")

    print("\n== 2) out-of-table coverage (semantic search) ==")
    for q in ["orange", "salmon", "tofu", "fried rice"]:
        hit = kb.search(q, 1)[0]
        m = macros(hit)
        print(f"  {q:10s} -> {hit['description']}  ({m['kcal']:.0f} kcal/100g)")

    print("\n== 3) sample calorie totals (grounded in USDA) ==")
    egg = kb.lookup(db.get_by_name("egg")["usda_fdc_id"])
    kcal_egg = macros(egg)["kcal"] / 100.0 * 30.1
    print(f"  veg-egg intake 30.1g egg = {kcal_egg:.1f} kcal  (from USDA {macros(egg)['kcal']:.0f} kcal/100g)")

    dish = resolve_dish("fried_rice", DishDB(), db, kb)
    kcal_rice = dish["per_100g"]["kcal"] * 2.0
    print(f"  fried rice 200g (recipe) = {kcal_rice:.1f} kcal  "
          f"(recipe {dish['per_100g']['kcal']:.1f} kcal/100g)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
