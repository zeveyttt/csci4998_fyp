from src.nutrition import NutritionDB


class CalorieCalculator:
    def __init__(self, nutrition_db=None):
        self.db = nutrition_db or NutritionDB()

    def calculate(self, cls_id, weight_grams):
        """
        Returns (name, calories, macros) or (None, 0, None) if unknown.
        """
        entry = self.db.get_by_class_id(cls_id)
        if entry is None:
            return None, 0.0, None

        name, info = entry
        calories = weight_grams * info["cal_per_gram"]
        macros = {
            "protein_g": weight_grams * info.get("protein_per_g", 0),
            "carbs_g": weight_grams * info.get("carbs_per_g", 0),
            "fat_g": weight_grams * info.get("fat_per_g", 0),
        }
        return name, calories, macros

    def calculate_by_name(self, food_name, weight_grams):
        info = self.db.get_by_name(food_name)
        if info is None:
            return None, 0.0, None
        calories = weight_grams * info["cal_per_gram"]
        macros = {
            "protein_g": weight_grams * info.get("protein_per_g", 0),
            "carbs_g": weight_grams * info.get("carbs_per_g", 0),
            "fat_g": weight_grams * info.get("fat_per_g", 0),
        }
        return food_name, calories, macros