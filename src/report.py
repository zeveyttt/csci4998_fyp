from __future__ import annotations

from typing import Optional

from configs import settings
from configs.settings import USDA_DIR, VECTOR_INDEX_DIR
from src.llm import (
    LLMError,
    SYSTEM_PROMPT,
    build_llm,
    build_user_prompt,
    extract_json,
)
from src.nutrition import NutritionDB
from src.rag import (
    CARBS_ID,
    ENERGY_ID,
    FAT_ID,
    PROTEIN_ID,
    CharNGramEmbedder,
    USDAKnowledgeBase,
)


class DietaryReportGenerator:
    def __init__(self, kb: Optional[USDAKnowledgeBase] = None,
                 llm=None, db: Optional[NutritionDB] = None):
        self.kb = kb
        self.llm = llm
        self.db = db or NutritionDB()

    # resources
    def _load_kb(self) -> USDAKnowledgeBase:
        if self.kb is not None:
            return self.kb
        if (VECTOR_INDEX_DIR / "vectors.npy").exists():
            self.kb = USDAKnowledgeBase.load(VECTOR_INDEX_DIR)
        else:
            self.kb = USDAKnowledgeBase.build(
                USDA_DIR / "food.csv",
                USDA_DIR / "food_nutrient.csv",
                USDA_DIR / "nutrient.csv",
                embedder=CharNGramEmbedder(),
                save_dir=VECTOR_INDEX_DIR,
            )
        return self.kb

    def _resolve_llm(self):
        if self.llm is not None:
            return self.llm
        self.llm = build_llm(settings)
        return self.llm

    # main entry point
    def generate(self, meal_result: dict, user_question: Optional[str] = None,
                 dish_name: Optional[str] = None,
                 llm_correct: bool = False,
                 image_paths: Optional[list] = None) -> dict:
        kb = self._load_kb()

        corrections_info = None
        if llm_correct:
            correction_llm = self._resolve_llm()
            if correction_llm is not None:
                from src.corrector import (
                    CORRECTION_SYSTEM_PROMPT,
                    apply_corrections,
                    build_correction_prompt,
                    parse_corrections,
                )
                try:
                    if image_paths and hasattr(correction_llm, "complete_with_images"):
                        raw = correction_llm.complete_with_images(
                            CORRECTION_SYSTEM_PROMPT,
                            build_correction_prompt(meal_result),
                            image_paths,
                            json_mode=True,
                        )
                    else:
                        raw = correction_llm.complete(
                            CORRECTION_SYSTEM_PROMPT,
                            build_correction_prompt(meal_result),
                        )
                    parsed = parse_corrections(raw)
                    if parsed and parsed.get("corrections"):
                        meal_result = apply_corrections(
                            meal_result, parsed["corrections"]
                        )
                        corrections_info = parsed
                        if parsed.get("dish") and not dish_name:
                            dish_name = parsed["dish"]
                except LLMError as exc:
                    print(f"[report] LLM correction failed: {exc}")

        if dish_name:
            items, totals = self._resolve_dish(meal_result, dish_name, kb)
        else:
            items, totals = self._resolve_and_compute(meal_result, kb)

        # Numbers are the single source of truth. The LLM may only add prose.
        numeric = {"summary": totals, "items": items}
        report_text: Optional[str] = None
        caveats: list[str] = []
        llm_used = False

        llm = self._resolve_llm()
        if llm is not None:
            context = {
                "system": "BAIFCNE",
                "items": items,
                "totals": totals,
                "note": (
                    "All numbers below are computed from the geometric pipeline "
                    "and the retrieved USDA facts; do not change them."
                ),
            }
            try:
                raw = llm.complete(SYSTEM_PROMPT, build_user_prompt(context, user_question))
                parsed = extract_json(raw)
                if isinstance(parsed, dict):
                    report_text = parsed.get("report") or None
                    caveats = parsed.get("caveats") or []
                    llm_used = True
            except LLMError as exc:
                print(f"[report] LLM unavailable, using deterministic report: {exc}")

        if not report_text:
            report_text = self._deterministic_prose(numeric)

        sources = self._sources(items)
        markdown = self._render_markdown(numeric, report_text, caveats, sources)
        return {
            "format": "llm" if llm_used else "deterministic",
            "json": {"summary": totals, "items": items, "report": report_text,
                     "caveats": caveats},
            "markdown": markdown,
            "sources": sources,
            "corrections": corrections_info,
        }

    # retrieval + deterministic computation
    def _resolve_dish(self, meal_result: dict, dish_name: str,
                      kb: USDAKnowledgeBase):
        from src.dish import DishDB, resolve_dish

        dish = resolve_dish(dish_name, DishDB(), self.db, kb)
        intake_g = sum(float(it.get("intake_g", 0.0))
                       for it in meal_result.get("items", []))
        per100 = dish["per_100g"]
        item = {
            "name": dish.get("name_zh") or dish_name,
            "dish": dish_name,
            "intake_g": round(intake_g, 1),
            "intake_kcal": round(intake_g * per100["kcal"] / 100.0, 1),
            "protein_g": round(intake_g * per100["protein_g"] / 100.0, 2),
            "carbs_g": round(intake_g * per100["carbs_g"] / 100.0, 2),
            "fat_g": round(intake_g * per100["fat_g"] / 100.0, 2),
            "source_fdc_id": None,
            "source_description": (
                f"recipe {dish_name} ({dish['recipe_grams']}g, "
                f"{len(dish['ingredients'])} ingredients)"
            ),
            "recipe": dish["ingredients"],
        }
        items = [item]
        totals = {
            "intake_kcal": item["intake_kcal"],
            "protein_g": item["protein_g"],
            "carbs_g": item["carbs_g"],
            "fat_g": item["fat_g"],
        }
        if "total_intake_calories" in meal_result:
            totals["pipeline_intake_kcal"] = round(
                float(meal_result["total_intake_calories"]), 1
            )
        return items, totals

    def _resolve_and_compute(self, meal_result: dict, kb: USDAKnowledgeBase):
        items = []
        totals = {"intake_kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0,
                  "fat_g": 0.0}

        for it in meal_result.get("items", []):
            name = it.get("name")
            intake_g = float(it.get("intake_g", 0.0))
            db_entry = self.db.get_by_name(name)

            record = None
            fdc_id = None
            if db_entry and db_entry.get("usda_fdc_id"):
                fdc_id = db_entry["usda_fdc_id"]
                record = kb.lookup(fdc_id)
            if record is None:
                hits = kb.search(name, k=1)
                if hits:
                    record = hits[0]
                    fdc_id = record["fdc_id"]

            per_100 = self._macro_per_100g(record)
            if per_100 is None and db_entry:
                per_100 = {
                    "kcal": float(db_entry.get("cal_per_gram", 0.0)) * 100.0,
                    "protein_g": float(db_entry.get("protein_per_g", 0.0)) * 100.0,
                    "carbs_g": float(db_entry.get("carbs_per_g", 0.0)) * 100.0,
                    "fat_g": float(db_entry.get("fat_per_g", 0.0)) * 100.0,
                }
            if per_100 is None:
                per_100 = {"kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0,
                           "fat_g": 0.0}

            item = {
                "name": name,
                "intake_g": round(intake_g, 1),
                "intake_kcal": round(intake_g * per_100["kcal"] / 100.0, 1),
                "protein_g": round(intake_g * per_100["protein_g"] / 100.0, 2),
                "carbs_g": round(intake_g * per_100["carbs_g"] / 100.0, 2),
                "fat_g": round(intake_g * per_100["fat_g"] / 100.0, 2),
                "source_fdc_id": fdc_id,
                "source_description": record["description"] if record else None,
            }
            items.append(item)
            totals["intake_kcal"] += item["intake_kcal"]
            totals["protein_g"] += item["protein_g"]
            totals["carbs_g"] += item["carbs_g"]
            totals["fat_g"] += item["fat_g"]

        for k in totals:
            totals[k] = round(totals[k], 1)
        if "total_intake_calories" in meal_result:
            totals["pipeline_intake_kcal"] = round(
                float(meal_result["total_intake_calories"]), 1
            )
        return items, totals

    @staticmethod
    def _macro_per_100g(record) -> Optional[dict]:
        if not record:
            return None
        nutrients = record.get("nutrients", {})

        def by_id(nid):
            entry = nutrients.get(nid)
            return float(entry["amount"]) if entry else None

        def by_name(name):
            for entry in nutrients.values():
                if entry.get("name") == name:
                    return float(entry["amount"])
            return None

        kcal = by_id(ENERGY_ID) if by_id(ENERGY_ID) is not None else by_name("Energy")
        if kcal is None:
            return None
        return {
            "kcal": kcal,
            "protein_g": by_id(PROTEIN_ID) if by_id(PROTEIN_ID) is not None else (by_name("Protein") or 0.0),
            "carbs_g": by_id(CARBS_ID) if by_id(CARBS_ID) is not None else (by_name("Carbohydrate, by difference") or 0.0),
            "fat_g": by_id(FAT_ID) if by_id(FAT_ID) is not None else (by_name("Total lipid (fat)") or 0.0),
        }

    @staticmethod
    def _sources(items) -> list[dict]:
        return [
            {
                "name": it["name"],
                "fdc_id": it.get("source_fdc_id"),
                "description": it.get("source_description"),
            }
            for it in items
        ]

    # text + markdown
    @staticmethod
    def _deterministic_prose(numeric: dict) -> str:
        s = numeric.get("summary", {})
        return (
            f"This meal provides approximately {s.get('intake_kcal', 0):.1f} kcal, "
            f"{s.get('protein_g', 0):.1f} g of protein, "
            f"{s.get('carbs_g', 0):.1f} g of carbohydrates, and "
            f"{s.get('fat_g', 0):.1f} g of fat."
        )

    def _render_markdown(self, numeric, report_text, caveats, sources) -> str:
        lines = ["# Dietary Report", ""]
        if report_text:
            lines += [report_text, ""]

        s = numeric.get("summary", {})
        lines += [
            "## Total Intake",
            "",
            f"- Calories: {s.get('intake_kcal', 0):.1f} kcal",
            f"- Protein: {s.get('protein_g', 0):.1f} g",
            f"- Carbohydrates: {s.get('carbs_g', 0):.1f} g",
            f"- Fat: {s.get('fat_g', 0):.1f} g",
        ]
        if "pipeline_intake_kcal" in s:
            lines.append(f"- Geometry Pipeline Reference: {s['pipeline_intake_kcal']:.1f} kcal")

        lines += [
            "",
            "## Itemized Breakdown",
            "",
            "| Food | Intake (g) | Calories (kcal) | Protein (g) | Carbs (g) | Fat (g) |",
            "|---|---|---|---|---|---|",
        ]
        for it in numeric.get("items", []):
            lines.append(
                f"| {it['name']} | {it['intake_g']:.1f} | {it['intake_kcal']:.1f} | "
                f"{it['protein_g']:.2f} | {it['carbs_g']:.2f} | {it['fat_g']:.2f} |"
            )

        if caveats:
            lines += ["", "## Caveats", ""]
            lines += [f"- {c}" for c in caveats]

        if sources:
            lines += ["", "## Data Sources", ""]
            for src in sources:
                desc = src.get("description") or "—"
                lines.append(f"- {src['name']}: {desc} (fdc_id {src.get('fdc_id')})")

        return "\n".join(lines)
