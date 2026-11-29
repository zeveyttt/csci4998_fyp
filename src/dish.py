"""Composite-dish nutrition by recipe decomposition (ingredient-level RAG)."""

from __future__ import annotations

from pathlib import Path

import yaml

from configs.settings import BASE_DIR

DISHES_PATH = BASE_DIR / "configs" / "dishes.yaml"

ENERGY_ID = 1008
PROTEIN_ID = 1003
CARBS_ID = 1005
FAT_ID = 1004


class DishDB:
    def __init__(self, path=DISHES_PATH):
        self.path = Path(path)
        if self.path.exists():
            self._data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        else:
            self._data = {}

    def get(self, name):
        return self._data.get(name)

    def names(self):
        return list(self._data.keys())


def _macro_per_100g(record) -> dict:
    if not record:
        return {"kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}
    nutrients = record.get("nutrients", {})

    def by_id(nid):
        entry = nutrients.get(nid)
        return float(entry["amount"]) if entry else None

    def by_name(name):
        for entry in nutrients.values():
            if entry.get("name") == name:
                return float(entry["amount"])
        return None

    kcal = by_id(ENERGY_ID)
    if kcal is None:
        kcal = by_name("Energy") or 0.0
    protein = by_id(PROTEIN_ID)
    if protein is None:
        protein = by_name("Protein") or 0.0
    carbs = by_id(CARBS_ID)
    if carbs is None:
        carbs = by_name("Carbohydrate, by difference") or 0.0
    fat = by_id(FAT_ID)
    if fat is None:
        fat = by_name("Total lipid (fat)") or 0.0
    return {"kcal": kcal, "protein_g": protein, "carbs_g": carbs, "fat_g": fat}


def _lookup_ingredient(name: str, fdc_id, nutrition_db, kb) -> dict | None:
    if fdc_id:
        record = kb.lookup(fdc_id)
        if record:
            return record
    # Preferred: exact fdc_id already mapped in the 30-class nutrition DB.
    db_entry = nutrition_db.get_by_name(name)
    if db_entry and db_entry.get("usda_fdc_id"):
        record = kb.lookup(db_entry["usda_fdc_id"])
        if record:
            return record
    # Fallback: semantic retrieval over the USDA descriptions.
    hits = kb.search(name, k=1)
    return hits[0] if hits else None


def resolve_dish(dish_name: str, dish_db: DishDB, nutrition_db, kb) -> dict:
    dish = dish_db.get(dish_name)
    if not dish:
        raise KeyError(f"unknown dish '{dish_name}' in {dish_db.path}")

    totals = {"kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}
    total_grams = 0.0
    breakdown = []

    for ing in dish.get("ingredients", []):
        name = ing.get("name")
        grams = float(ing.get("grams", 0.0))
        record = _lookup_ingredient(name, ing.get("fdc_id"), nutrition_db, kb)
        per100 = _macro_per_100g(record)
        total_grams += grams
        for key in totals:
            totals[key] += per100[key] * grams / 100.0
        breakdown.append({
            "name": name,
            "grams": grams,
            "fdc_id": record.get("fdc_id") if record else None,
            "description": record.get("description") if record else None,
            "per_100g": {k: round(v, 2) for k, v in per100.items()},
        })

    per_100g = {k: round(totals[k] / total_grams * 100.0, 2) for k in totals}
    return {
        "dish": dish_name,
        "name_zh": dish.get("name_zh"),
        "recipe_grams": round(total_grams, 1),
        "per_100g": per_100g,
        "ingredients": breakdown,
    }
