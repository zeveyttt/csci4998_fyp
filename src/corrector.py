"""LLM-assisted correction of computed intake (text-only, structured, bounded)."""

from __future__ import annotations

import json
from copy import deepcopy

from src.llm import extract_json

FACTOR_MIN = 0.5
FACTOR_MAX = 1.5

CORRECTION_SYSTEM_PROMPT = (
    "You are a QA step in a food-intake estimation pipeline. You receive a JSON "
    "summary of the detected foods and their computed intake. Identify likely "
    "errors and return ONLY valid JSON with this schema:\n"
    '{"corrections": [{"item": "<food name>", "factor": <0.5 to 1.5>, '
    '"reason": "<short reason>", "confidence": <0 to 1>}], "dish": null, '
    '"note": "<optional>"}.\n'
    "A correction rescales that item's intake grams. Do not invent numbers "
    "outside this schema. If unsure, return an empty corrections list."
)


def build_correction_prompt(meal_result: dict) -> str:
    summary = {
        "items": meal_result.get("items", []),
        "total_intake_calories": meal_result.get("total_intake_calories"),
        "rectified": meal_result.get("rectified"),
        "tilt_deg": meal_result.get("tilt_deg"),
    }
    return (
        "Detected meal (source of truth):\n"
        + json.dumps(summary, ensure_ascii=False, indent=2)
        + "\n\nReturn corrections JSON only."
    )


def parse_corrections(raw_text: str) -> dict | None:
    parsed = extract_json(raw_text)
    if not isinstance(parsed, dict):
        return None

    corrections = []
    for c in parsed.get("corrections", []) or []:
        if not isinstance(c, dict):
            continue
        name = c.get("item")
        if not name:
            continue
        try:
            factor = float(c.get("factor", 1.0))
        except (TypeError, ValueError):
            continue
        factor = min(FACTOR_MAX, max(FACTOR_MIN, factor))
        try:
            confidence = min(1.0, max(0.0, float(c.get("confidence", 0.0))))
        except (TypeError, ValueError):
            confidence = 0.0
        corrections.append({
            "item": str(name),
            "factor": round(factor, 3),
            "reason": str(c.get("reason", "")),
            "confidence": round(confidence, 3),
        })

    return {
        "corrections": corrections,
        "dish": parsed.get("dish"),
        "note": parsed.get("note", ""),
    }


def apply_corrections(meal_result: dict, corrections: list[dict]) -> dict:
    """Rescale per-item intake by bounded factors; recompute the total."""
    out = deepcopy(meal_result)
    items = out.get("items", [])
    for c in corrections:
        name = c.get("item")
        factor = min(FACTOR_MAX, max(FACTOR_MIN, float(c.get("factor", 1.0))))
        for it in items:
            if it.get("name") == name:
                it["intake_g"] = float(it.get("intake_g", 0.0)) * factor
                it["intake_calories"] = float(it.get("intake_calories", 0.0)) * factor
    total = sum(float(it.get("intake_calories", 0.0)) for it in items)
    out["total_intake_calories"] = round(total, 1)
    out["_llm_corrections"] = corrections
    return out
