"""
Build nutrition_db.yaml from USDA SR Legacy CSV files.

Usage:
    python scripts/build_nutrition_db.py

Input:
    data/external/usda_sr_legacy/food.csv
    data/external/usda_sr_legacy/food_nutrient.csv
    data/external/usda_sr_legacy/nutrient.csv

Output:
    configs/nutrition_db.yaml
"""

import sys
from pathlib import Path

import pandas as pd
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Path
BASE_DIR = Path(__file__).resolve().parent.parent
USDA_DIR = BASE_DIR / "data" / "external" / "usda_sr_legacy"
OUTPUT_PATH = BASE_DIR / "configs" / "nutrition_db.yaml"

# Nutrient IDs (USDA standard)
NUTRIENT_IDS = {
    "cal_per_100g": 1008,       # Energy (kcal)
    "protein_per_100g": 1003,   # Protein
    "carbs_per_100g": 1005,     # Carbohydrate, by difference
    "fat_per_100g": 1004,       # Total lipid (fat)
}

# Food mapping
FOOD_MAP = {
    "apple": {
        "class_id": 0,
        "usda_match": "Apples, raw, with skin (Includes foods for USDA's Food Distribution Program)",
        "density_g_per_cm3": 0.78,
        "height_cm": 5.0,
        "category": "fruit",
    },
    "avocado": {
        "class_id": 1,
        "usda_match": "Avocados, raw, all commercial varieties",
        "density_g_per_cm3": 0.92,
        "height_cm": 7.0,
        "category": "fruit",
    },
    "banana": {
        "class_id": 2,
        "usda_match": "Bananas, raw",
        "density_g_per_cm3": 0.82,
        "height_cm": 4.0,
        "category": "fruit",
    },
    "bread-white": {
        "class_id": 3,
        "usda_match": "Bread, white, commercially prepared (includes soft bread crumbs)",
        "density_g_per_cm3": 0.25,
        "height_cm": 1.2,
        "category": "baked",
    },
    "bread-wholemeal": {
        "class_id": 4,
        "usda_match": "Bread, whole-wheat, commercially prepared",
        "density_g_per_cm3": 0.26,
        "height_cm": 1.2,
        "category": "baked",
    },
    "broccoli": {
        "class_id": 5,
        "usda_match": "Broccoli, raw",
        "density_g_per_cm3": 0.35,
        "height_cm": 5.0,
        "category": "vegetable",
    },
    "butter": {
        "class_id": 6,
        "usda_match": "Butter, salted",
        "density_g_per_cm3": 0.91,
        "height_cm": 1.0,
        "category": "dairy",
    },
    "carrot": {
        "class_id": 7,
        "usda_match": "Carrots, raw",
        "density_g_per_cm3": 0.65,
        "height_cm": 3.0,
        "category": "vegetable",
    },
    "cheese": {
        "class_id": 8,
        "usda_match": "Cheese, cheddar",
        "density_g_per_cm3": 1.1,
        "height_cm": 1.0,
        "category": "dairy",
    },
    "chicken": {
        "class_id": 9,
        "usda_match": "Chicken, broilers or fryers, breast, meat only, cooked, roasted",
        "density_g_per_cm3": 0.95,
        "height_cm": 2.0,
        "category": "protein",
    },
    "coffee-with-caffeine": {
        "class_id": 10,
        "usda_match": "Beverages, coffee, brewed, prepared with tap water",
        "density_g_per_cm3": 1.0,
        "height_cm": 6.0,
        "category": "beverage",
    },
    "cucumber": {
        "class_id": 11,
        "usda_match": "Cucumber, with peel, raw",
        "density_g_per_cm3": 0.95,
        "height_cm": 2.0,
        "category": "vegetable",
    },
    "egg": {
        "class_id": 12,
        "usda_match": "Egg, whole, raw, fresh",
        "density_g_per_cm3": 1.03,
        "height_cm": 2.5,
        "category": "protein",
    },
    "espresso-with-caffeine": {
        "class_id": 13,
        "usda_match": "Beverages, coffee, brewed, espresso, restaurant-prepared",
        "density_g_per_cm3": 1.0,
        "height_cm": 4.0,
        "category": "beverage",
    },
    "hard-cheese": {
        "class_id": 14,
        "usda_match": "Cheese, parmesan, hard",
        "density_g_per_cm3": 1.1,
        "height_cm": 1.0,
        "category": "dairy",
    },
    "jam": {
        "class_id": 15,
        "usda_match": "Jams and preserves",
        "density_g_per_cm3": 1.3,
        "height_cm": 1.0,
        "category": "spread",
    },
    "mixed-salad-chopped-without-sauce": {
        "class_id": 16,
        "usda_match": "Lettuce, green leaf, raw",
        "density_g_per_cm3": 0.35,
        "height_cm": 4.0,
        "category": "vegetable",
        "note": "approx: SR Legacy has no plain mixed-salad entry",
    },
    "mixed-vegetables": {
        "class_id": 17,
        "usda_match": "Vegetables, mixed, frozen, cooked, boiled, drained, without salt",
        "density_g_per_cm3": 0.55,
        "height_cm": 3.0,
        "category": "vegetable",
    },
    "pasta-spaghetti": {
        "class_id": 18,
        "usda_match": "Pasta, cooked, enriched, without added salt",
        "density_g_per_cm3": 0.7,
        "height_cm": 3.0,
        "category": "prepared",
    },
    "potatoes-steamed": {
        "class_id": 19,
        "usda_match": "Potatoes, boiled, cooked without skin, flesh, without salt",
        "density_g_per_cm3": 0.8,
        "height_cm": 3.0,
        "category": "vegetable",
    },
    "rice": {
        "class_id": 20,
        "usda_match": "Rice, white, long-grain, regular, enriched, cooked",
        "density_g_per_cm3": 0.9,
        "height_cm": 2.5,
        "category": "prepared",
    },
    "salad-leaf-salad-green": {
        "class_id": 21,
        "usda_match": "Lettuce, green leaf, raw",
        "density_g_per_cm3": 0.3,
        "height_cm": 3.0,
        "category": "vegetable",
    },
    "sweet-pepper": {
        "class_id": 22,
        "usda_match": "Peppers, sweet, red, raw",
        "density_g_per_cm3": 0.55,
        "height_cm": 3.0,
        "category": "vegetable",
    },
    "tea": {
        "class_id": 23,
        "usda_match": "Beverages, tea, black, brewed, prepared with tap water",
        "density_g_per_cm3": 1.0,
        "height_cm": 6.0,
        "category": "beverage",
    },
    "tomato": {
        "class_id": 24,
        "usda_match": "Tomatoes, red, ripe, raw, year round average",
        "density_g_per_cm3": 0.95,
        "height_cm": 4.0,
        "category": "vegetable",
    },
    "tomato-sauce": {
        "class_id": 25,
        "usda_match": "Tomato products, canned, sauce",
        "density_g_per_cm3": 1.05,
        "height_cm": 1.0,
        "category": "sauce",
    },
    "water": {
        "class_id": 26,
        "usda_match": None,
        "density_g_per_cm3": 1.0,
        "height_cm": 6.0,
        "category": "beverage",
    },
    "white-coffee-with-caffeine": {
        "class_id": 27,
        "usda_match": "Beverages, coffee, brewed, prepared with tap water",
        "density_g_per_cm3": 1.0,
        "height_cm": 6.0,
        "category": "beverage",
        "note": "approx: milk component not included",
    },
    "wine-red": {
        "class_id": 28,
        "usda_match": "Alcoholic beverage, wine, table, red",
        "density_g_per_cm3": 1.0,
        "height_cm": 6.0,
        "category": "beverage",
    },
    "wine-white": {
        "class_id": 29,
        "usda_match": "Alcoholic beverage, wine, table, white",
        "density_g_per_cm3": 1.0,
        "height_cm": 6.0,
        "category": "beverage",
    },
}

# The fine-tuned model has 30 classes (indices 0-29); anything outside is a bug.
_CLASS_ID_MAX = 29


def load_usda():
    """Load the three needed CSV files."""
    print(f"Loading USDA CSVs from {USDA_DIR}...")
    food = pd.read_csv(USDA_DIR / "food.csv")
    food_nutrient = pd.read_csv(USDA_DIR / "food_nutrient.csv")
    nutrient = pd.read_csv(USDA_DIR / "nutrient.csv")
    print(f"  food.csv: {len(food)} rows")
    print(f"  food_nutrient.csv: {len(food_nutrient)} rows")
    print(f"  nutrient.csv: {len(nutrient)} rows")
    return food, food_nutrient, nutrient


def find_food(food, description_keyword):
    """Find a food by exact description (case-insensitive)."""
    mask = food["description"].str.lower() == description_keyword.lower()
    matches = food[mask]
    if len(matches) == 0:
        # Try substring fallback
        mask = food["description"].str.lower().str.contains(
            description_keyword.lower(), regex=False, na=False
        )
        matches = food[mask]
    return matches


def get_nutrients(food_nutrient, fdc_id):
    """Extract nutrient values per 100g for a given fdc_id."""
    rows = food_nutrient[food_nutrient["fdc_id"] == fdc_id]
    result = {}
    for key, nid in NUTRIENT_IDS.items():
        val = rows[rows["nutrient_id"] == nid]["amount"]
        result[key] = float(val.iloc[0]) if len(val) > 0 else 0.0
    return result


def build_entry(name, config, food, food_nutrient):
    """Build one food entry for the YAML."""
    usda_match = config.get("usda_match")

    # Liquids such as water have no meaningful USDA nutrient row (0 kcal).
    if usda_match is None:
        entry = {
            "class_id": config["class_id"],
            "category": config.get("category", "other"),
            "usda_description": None,
            "usda_fdc_id": None,
            "density_g_per_cm3": config["density_g_per_cm3"],
            "height": {
                "base_cm": config["height_cm"],
                "scale": 1.0,
                "samples": [],
            },
            "cal_per_gram": 0.0,
            "protein_per_g": 0.0,
            "carbs_per_g": 0.0,
            "fat_per_g": 0.0,
        }
        if config.get("note"):
            entry["note"] = config["note"]
        print(f"  💧 {name}: no USDA entry (water) -> 0 kcal")
        return entry

    matches = find_food(food, usda_match)
    if len(matches) == 0:
        print(f"  ⚠️  {name}: no USDA match for '{usda_match}'")
        return None

    # Take first match
    row = matches.iloc[0]
    fdc_id = row["fdc_id"]
    usda_desc = row["description"]
    nutrients = get_nutrients(food_nutrient, fdc_id)

    cal_per_100g = nutrients["cal_per_100g"]
    if cal_per_100g == 0:
        print(f"  ⚠️  {name}: no calorie data (fdc_id={fdc_id})")
        return None

    entry = {
        "class_id": config["class_id"],
        "category": config.get("category", "other"),
        "usda_description": usda_desc,
        "usda_fdc_id": int(fdc_id),
        "density_g_per_cm3": config["density_g_per_cm3"],
        "height": {
            "base_cm": config["height_cm"],
            "scale": 1.0,
            "samples": [],
        },
        "cal_per_gram": round(cal_per_100g / 100.0, 4),
        "protein_per_g": round(nutrients["protein_per_100g"] / 100.0, 4),
        "carbs_per_g": round(nutrients["carbs_per_100g"] / 100.0, 4),
        "fat_per_g": round(nutrients["fat_per_100g"] / 100.0, 4),
    }
    if config.get("note"):
        entry["note"] = config["note"]
    print(f"  ✅ {name}: {usda_desc} → {cal_per_100g:.1f} kcal/100g")
    return entry


def validate_class_ids():
    """
    Fail loudly on class_id mistakes -- this is how the banana=56 / donut=53 bug
    went unnoticed: a wrong id still builds a perfectly valid YAML entry, it just
    never matches a real detection.
    """
    seen = {}
    problems = []
    for name, config in FOOD_MAP.items():
        cid = config["class_id"]
        if not (0 <= cid <= _CLASS_ID_MAX):
            problems.append(f"{name}: class_id {cid} is outside 0-{_CLASS_ID_MAX}")
        if cid in seen:
            problems.append(f"{name} and {seen[cid]} both claim class_id {cid}")
        seen[cid] = name
    if problems:
        raise ValueError("FOOD_MAP class_id problems:\n  " + "\n  ".join(problems))
    print(f"class_id check: {len(FOOD_MAP)} foods, all unique and in range")


def main():
    validate_class_ids()
    food, food_nutrient, nutrient = load_usda()

    db = {}
    print("\nBuilding nutrition entries:")
    for name, config in FOOD_MAP.items():
        entry = build_entry(name, config, food, food_nutrient)
        if entry is not None:
            db[name] = entry

    # Write YAML
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write("# Auto-generated base values from USDA SR Legacy\n")
        f.write("# Source: https://fdc.nal.usda.gov/download-datasets\n")
        f.write("# height.base_cm comes from this script; height.scale / height.samples\n")
        f.write("# are maintained by scripts/calibrate_heights.py\n")
        f.write("# effective_height_cm = height.base_cm * height.scale\n\n")
        yaml.dump(db, f, sort_keys=False, allow_unicode=True, default_flow_style=False)

    print(f"\n✅ Wrote {len(db)} foods to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
