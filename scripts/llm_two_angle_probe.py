"""Pass BOTH images' coin calibration to the LLM.

Each before/after image gets its own coin detection + perspective correction,
and both tilt/scale values are sent to the LLM together with the mask areas and
the two photos.
"""

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import settings
from src.coin_detector import CoinDetector
from src.llm import build_llm, extract_json
from src.pipeline import SingleImagePipeline

TEST_DIR = PROJECT_ROOT / "tests" / "with coin"

PAIRS = [
    ("apple1-1.jpg", "apple1-4.jpg", 22.0),
    ("apple2-1.jpg", "apple2-3.jpg", 106.6),
    ("apple2-2.jpg", "apple2-4.jpg", 110.0),
    ("banana1-1.jpg", "banana1-3.jpg", 40.5),
    ("banana1-2.jpg", "banana1-4.jpg", 40.5),
    ("banana2-1.jpg", "banana2-3.jpg", 25.3),
    ("apple-slice1-1.jpg", "apple-slice1-2.jpg", 30.0),
    ("apple-slice1-1.jpg", "apple-slice1-3.jpg", 50.7),
    ("apple-slice1-2.jpg", "apple-slice1-4.jpg", 42.3),
    ("apple-banana1-1.jpg", "apple-banana1-2.jpg", 28.0),
    ("apple-banana1-1.jpg", "apple-banana1-3.jpg", 53.2),
    ("apple-banana2-1.jpg", "apple-banana2-2.jpg", 49.3),
    ("egg1.jpg", "egg2.jpg", 60.0),
    ("veg1.jpg", "veg2.jpg", 44.5),
    ("veg3.jpg", "veg4.jpg", 41.7),
    ("veg1.jpg", "veg4.jpg", 44.4),
    ("veg-egg.jpg", "veg-egg2.jpg", 30.1),
    ("veg-egg.jpg", "veg-egg3.jpg", 63.5),
    ("rice1.jpg", "rice2.jpg", 32.6),
    ("rice1.jpg", "rice3.jpg", 84.1),
    ("rice-egg1.jpg", "rice-egg3.jpg", 29.3),
    ("rice-egg1.jpg", "rice-egg4.jpg", 96.4),
    ("scrambled-egg1.jpg", "scrambled-eggs2.jpg", 24.6),
    ("egg-fried-rice1.jpg", "egg-fried-rice2.jpg", 96.3),
    ("egg-fried-rice1.jpg", "egg-fried-rice3.jpg", 96.3),
    ("egg-fried-rice1.jpg", "egg-fried-rice4.jpg", 163.7),
]

SYSTEM_PROMPT = (
    "You receive before/after meal photos and, for each detected food item, its "
    "segmentation mask footprint area in cm2, its food class, and the camera "
    "tilt/scale of BOTH images. The mask areas may be wrong. Estimate the "
    "ACTUAL consumed weight in grams for each food, correcting the mask area if "
    "needed. Return ONLY valid JSON:\n"
    '{"items": [{"name": "<food>", "intake_g": <number>}], "reasoning": "<short>"}'
)


def coin_info(coin):
    return {
        "tilt_deg": round(float(coin.get("tilt_deg", 0.0) or 0.0), 2),
        "pixels_per_cm": round(float(coin.get("pixels_per_cm", 0.0) or 0.0), 2),
    }


def build_prompt(coins, items):
    data = {"coins": coins, "items": items}
    return (
        "Detected items and both camera calibrations (correct if wrong):\n"
        + json.dumps(data, ensure_ascii=False, indent=2)
        + "\n\nBefore and after photos are attached. Return JSON only."
    )


def call_llm(llm, prompt, paths):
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
        except Exception:
            continue
    return None


def main() -> int:
    llm = build_llm(settings)
    if llm is None:
        print("No LLM configured. Set BAIFCNE_LLM_* in proj/.env first.")
        return 1

    pipe = SingleImagePipeline()
    print(f"{'pair':30s} {'actual':>7s} {'llm':>7s} {'llm%':>7s}")
    print("-" * 58)

    abs_errors = []
    item_rows = []
    for before_name, after_name, actual in PAIRS:
        before = TEST_DIR / before_name
        after = TEST_DIR / after_name
        try:
            coin_b = CoinDetector.detect_coin(str(before))
            coin_a = CoinDetector.detect_coin(str(after))
            res_b = pipe.run(
                str(before), pixels_per_cm=coin_b["pixels_per_cm"],
                coin_ellipse=coin_b.get("ellipse"), save_prefix="probe_before",
                rectify_max_width=2400,
            )
            res_a = pipe.run(
                str(after), pixels_per_cm=coin_a["pixels_per_cm"],
                coin_ellipse=coin_a.get("ellipse"), save_prefix="probe_after",
                rectify_max_width=2400,
            )
        except Exception as exc:
            print(f"{before_name}->{after_name}: SKIP {exc}")
            continue

        items = []
        for role, res in [("before", res_b), ("after", res_a)]:
            for idx, it in enumerate(res["items"]):
                items.append({
                    "id": f"{role}-{it['cls_id']}-{idx}",
                    "name": it["name"],
                    "role": role,
                    "area_cm2": round(float(it["area_cm2"]), 2),
                })

        coins = {"before": coin_info(coin_b), "after": coin_info(coin_a)}
        parsed = call_llm(llm, build_prompt(coins, items), [str(before), str(after)])
        if parsed is None:
            print(f"{before_name+'->'+after_name:30s} {actual:7.1f} {'--':>7s} {'--':>7s}")
            continue

        its = parsed.get("items") or []
        llm_g = round(sum(float(it.get("intake_g", 0.0)) for it in its), 1)
        label = f"{before_name}->{after_name}"
        for it in its:
            item_rows.append({
                "pair": label,
                "item": it.get("name"),
                "intake_g": it.get("intake_g"),
                "reasoning": parsed.get("reasoning", ""),
            })
        error = (llm_g - actual) / actual * 100
        abs_errors.append(abs(error))
        print(f"{label:30s} {actual:7.1f} {llm_g:7.1f} {error:+6.1f}%")

    print("-" * 58)
    if abs_errors:
        print(f"LLM(two-angle) MAPE: {sum(abs_errors)/len(abs_errors):.1f}%")
    out = settings.OUTPUT_DIR / "llm_two_angle_items.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair", "item", "intake_g", "reasoning"])
        w.writeheader()
        w.writerows(item_rows)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
