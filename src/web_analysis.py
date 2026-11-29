from __future__ import annotations

import json
import shutil
from pathlib import Path

from configs import settings
from src.coin_detector import CoinDetector
from src.llm import build_llm, extract_json
from src.nutrition import NutritionDB
from src.pipeline import SingleImagePipeline
from src.rag import (
    CARBS_ID,
    ENERGY_ID,
    FAT_ID,
    PROTEIN_ID,
    CharNGramEmbedder,
    USDAKnowledgeBase,
)

SYSTEM_PROMPT = (
    "You receive before/after meal photos, each detected food item's mask "
    "footprint area in cm2, its food class, and the camera tilt/scale of BOTH "
    "images. The mask areas may be wrong. Estimate the ACTUAL consumed weight "
    "in grams for each food, correcting the mask if needed. Return ONLY valid "
    "JSON:\n"
    '{"items":[{"name":"<food>","intake_g":<number>}],"reasoning":"<short>"}'
    " Write the reasoning in English."
)


def _coin_info(coin):
    return {
        "tilt_deg": round(float(coin.get("tilt_deg", 0.0) or 0.0), 2),
        "pixels_per_cm": round(float(coin.get("pixels_per_cm", 0.0) or 0.0), 2),
    }


def _build_prompt(coins, items):
    data = {"coins": coins, "items": items}
    return (
        "Detected items and both camera calibrations (correct if wrong):\n"
        + json.dumps(data, ensure_ascii=False, indent=2)
        + "\n\nBefore and after photos are attached. Return JSON only."
    )


def _call_llm(llm, prompt, paths):
    prompts = [
        prompt,
        prompt + "\n\nReturn ONLY valid JSON. No markdown fences, no commentary, "
                 "no trailing commas.",
    ]
    for p in prompts:
        try:
            raw = llm.complete_with_images(
                SYSTEM_PROMPT, p, paths, detail="auto", json_mode=True
            )
            parsed = extract_json(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception as exc:
            print(f"[web] LLM call failed: {exc}")
            continue
    return None


def _aggregate(items):
    by = {}
    for it in items:
        a = by.setdefault(it["name"], {"weight_g": 0.0, "calories": 0.0})
        a["weight_g"] += it["weight_g"]
        a["calories"] += it["calories"]
    return by


def _intake(before_items, after_items):
    b = _aggregate(before_items)
    a = _aggregate(after_items)
    rows = []
    for name, bi in b.items():
        ai = a.pop(name, {"weight_g": 0.0, "calories": 0.0})
        rows.append({
            "name": name,
            "before_g": round(bi["weight_g"], 1),
            "after_g": round(ai["weight_g"], 1),
            "intake_g": round(max(0.0, bi["weight_g"] - ai["weight_g"]), 1),
            "intake_kcal": round(max(0.0, bi["calories"] - ai["calories"]), 1),
        })
    return rows


_KB = None


def _load_kb():
    global _KB
    if _KB is None:
        if (settings.VECTOR_INDEX_DIR / "vectors.npy").exists():
            _KB = USDAKnowledgeBase.load(settings.VECTOR_INDEX_DIR)
        else:
            _KB = USDAKnowledgeBase.build(
                settings.USDA_DIR / "food.csv",
                settings.USDA_DIR / "food_nutrient.csv",
                settings.USDA_DIR / "nutrient.csv",
                embedder=CharNGramEmbedder(),
                save_dir=settings.VECTOR_INDEX_DIR,
            )
    return _KB


def _macros_per_100g(record):
    if not record:
        return None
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


def _enrich(rows, db, kb):
    out = []
    for r in rows:
        info = db.get_by_name(r["name"])
        g = r["intake_g"]
        per100 = None
        fdc_id = None
        description = None
        if info and info.get("usda_fdc_id"):
            fdc_id = info["usda_fdc_id"]
            rec = kb.lookup(fdc_id)
            per100 = _macros_per_100g(rec)
            description = rec["description"] if rec else None
        if per100 is None and info:
            per100 = {
                "kcal": float(info.get("cal_per_gram", 0.0)) * 100.0,
                "protein_g": float(info.get("protein_per_g", 0.0)) * 100.0,
                "carbs_g": float(info.get("carbs_per_g", 0.0)) * 100.0,
                "fat_g": float(info.get("fat_per_g", 0.0)) * 100.0,
            }
        if per100 is None:
            per100 = {"kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}
        out.append({
            "name": r["name"],
            "before_g": r["before_g"],
            "after_g": r["after_g"],
            "intake_g": r["intake_g"],
            "intake_kcal": round(g * per100["kcal"] / 100.0, 1),
            "protein_g": round(g * per100["protein_g"] / 100.0, 2),
            "carbs_g": round(g * per100["carbs_g"] / 100.0, 2),
            "fat_g": round(g * per100["fat_g"] / 100.0, 2),
            "source_fdc_id": fdc_id,
            "source_description": description,
        })
    return out


def _lookup_macros(name, db, kb):
    info = db.get_by_name(name)
    if info and info.get("usda_fdc_id"):
        rec = kb.lookup(info["usda_fdc_id"])
        per = _macros_per_100g(rec)
        if per:
            return per, info["usda_fdc_id"], rec["description"]
    hits = kb.search(name, 1)
    if hits:
        rec = hits[0]
        per = _macros_per_100g(rec)
        if per:
            return per, rec["fdc_id"], rec["description"]
    if info:
        per = {
            "kcal": float(info.get("cal_per_gram", 0.0)) * 100.0,
            "protein_g": float(info.get("protein_per_g", 0.0)) * 100.0,
            "carbs_g": float(info.get("carbs_per_g", 0.0)) * 100.0,
            "fat_g": float(info.get("fat_per_g", 0.0)) * 100.0,
        }
        return per, info.get("usda_fdc_id"), None
    return None, None, None


def _build_primary(llm_items, db, kb):
    out = []
    for it in llm_items:
        name = it.get("name")
        g = float(it.get("intake_g", 0.0))
        per100, fdc_id, description = _lookup_macros(name, db, kb)
        if per100 is None:
            per100 = {"kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}
        out.append({
            "name": name,
            # The LLM currently estimates consumed mass, not the two absolute
            # plate weights. Keep primary rows free of geometric values so the
            # report and itemized table refer to the same estimate.
            "before_g": None,
            "after_g": None,
            "intake_g": round(g, 1),
            "intake_kcal": round(g * per100["kcal"] / 100.0, 1),
            "protein_g": round(g * per100["protein_g"] / 100.0, 2),
            "carbs_g": round(g * per100["carbs_g"] / 100.0, 2),
            "fat_g": round(g * per100["fat_g"] / 100.0, 2),
            "source_fdc_id": fdc_id,
            "source_description": description,
        })
    return out


def _totals(items):
    return {
        "intake_g": round(sum(float(i.get("intake_g") or 0.0) for i in items), 1),
        "intake_kcal": round(sum(i["intake_kcal"] for i in items), 1),
        "protein_g": round(sum(i["protein_g"] for i in items), 1),
        "carbs_g": round(sum(i["carbs_g"] for i in items), 1),
        "fat_g": round(sum(i["fat_g"] for i in items), 1),
    }


def _prompt_items(res_b, res_a):
    items = []
    for role, res in [("before", res_b), ("after", res_a)]:
        for idx, it in enumerate(res["items"]):
            items.append({
                "id": f"{role}-{idx}",
                "name": it["name"],
                "role": role,
                "area_cm2": round(float(it["area_cm2"]), 2),
            })
    return items


def analyze(before_path, after_path, sid) -> dict:
    pipe = SingleImagePipeline()
    db = NutritionDB()
    kb = _load_kb()

    coin_b = CoinDetector.detect_coin(str(before_path))
    coin_a = CoinDetector.detect_coin(str(after_path))
    if coin_b.get("pixels_per_cm") is None:
        raise ValueError("no coin detected in before photo")
    if coin_a.get("pixels_per_cm") is None:
        raise ValueError("no coin detected in after photo")

    res_b = pipe.run(
        str(before_path), pixels_per_cm=coin_b["pixels_per_cm"],
        coin_ellipse=coin_b.get("ellipse"), save_prefix="before",
        rectify_max_width=2400,
    )
    res_a = pipe.run(
        str(after_path), pixels_per_cm=coin_a["pixels_per_cm"],
        coin_ellipse=coin_a.get("ellipse"), save_prefix="after",
        rectify_max_width=2400,
    )

    geo_items = _enrich(_intake(res_b["items"], res_a["items"]), db, kb)
    geo_totals = _totals(geo_items)

    coins = {"before": _coin_info(coin_b), "after": _coin_info(coin_a)}
    prompt_items = _prompt_items(res_b, res_a)

    llm = build_llm(settings)
    llm_items = []
    llm_reasoning = ""
    if llm is not None:
        parsed = _call_llm(llm, _build_prompt(coins, prompt_items),
                           [str(before_path), str(after_path)])
        if parsed:
            llm_items = parsed.get("items") or []
            llm_reasoning = parsed.get("reasoning", "")

    if llm_items:
        items = _build_primary(llm_items, db, kb)
        totals = _totals(items)
    else:
        items = geo_items
        totals = geo_totals

    sources = [
        {
            "name": i["name"],
            "fdc_id": i.get("source_fdc_id"),
            "description": i.get("source_description"),
        }
        for i in items
    ]

    report_text = (
        f"This meal contained approximately {totals['intake_g']:.1f} g of food, "
        f"providing {totals['intake_kcal']:.1f} kcal, "
        f"{totals['protein_g']:.1f} g protein, "
        f"{totals['carbs_g']:.1f} g carbohydrates, "
        f"and {totals['fat_g']:.1f} g fat."
    )
    if llm_items:
        lines = "\n".join(
            f"- {x.get('name')}: {x.get('intake_g')} g" for x in llm_items
        )
        report_text += "\n\nLLM per-item estimate:\n" + lines
        if llm_reasoning:
            report_text += "\n\nReasoning: " + llm_reasoning
    report_text += (
        f"\n\nGeometric pipeline reference: {geo_totals['intake_kcal']:.1f} kcal."
    )

    result_dir = settings.OUTPUT_DIR / sid
    result_dir.mkdir(parents=True, exist_ok=True)
    images = {}
    for name in (
        "before_result.jpg",
        "after_result.jpg",
        "before_food_mask.png",
        "after_food_mask.png",
        "before_coin_mask.png",
        "after_coin_mask.png",
    ):
        src = settings.OUTPUT_DIR / name
        if src.exists():
            shutil.copy2(src, result_dir / name)
            images[name] = f"/output/{sid}/{name}"

    return {
        "items": items,
        "summary": totals,
        "geometric_items": geo_items,
        "geometric_summary": geo_totals,
        "report": report_text,
        "caveats": [],
        "format": "llm" if llm_items else "deterministic",
        "sources": sources,
        "llm_items": llm_items,
        "llm_reasoning": llm_reasoning,
        "tilt_deg": coins["before"]["tilt_deg"],
        "tilt_before": coins["before"]["tilt_deg"],
        "tilt_after": coins["after"]["tilt_deg"],
        "coins": coins,
        "rectified": bool(res_b["rectified"] and res_a["rectified"]),
        "images": images,
    }
