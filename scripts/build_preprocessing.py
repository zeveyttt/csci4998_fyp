"""Build LLM-ready preprocessing packages for the 26 before/after pairs."""

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.coin_detector import CoinDetector
from src.pipeline import SingleImagePipeline

SRC = PROJECT_ROOT / "tests" / "with coin"
OUT = PROJECT_ROOT / "tests" / "preprocessed"

PAIRS = [
    ("apple1-1.jpg", "apple1-4.jpg"),
    ("apple2-1.jpg", "apple2-3.jpg"),
    ("apple2-2.jpg", "apple2-4.jpg"),
    ("banana1-1.jpg", "banana1-3.jpg"),
    ("banana1-2.jpg", "banana1-4.jpg"),
    ("banana2-1.jpg", "banana2-3.jpg"),
    ("apple-slice1-1.jpg", "apple-slice1-2.jpg"),
    ("apple-slice1-1.jpg", "apple-slice1-3.jpg"),
    ("apple-slice1-2.jpg", "apple-slice1-4.jpg"),
    ("apple-banana1-1.jpg", "apple-banana1-2.jpg"),
    ("apple-banana1-1.jpg", "apple-banana1-3.jpg"),
    ("apple-banana2-1.jpg", "apple-banana2-2.jpg"),
    ("egg1.jpg", "egg2.jpg"),
    ("veg1.jpg", "veg2.jpg"),
    ("veg3.jpg", "veg4.jpg"),
    ("veg1.jpg", "veg4.jpg"),
    ("veg-egg.jpg", "veg-egg2.jpg"),
    ("veg-egg.jpg", "veg-egg3.jpg"),
    ("rice1.jpg", "rice2.jpg"),
    ("rice1.jpg", "rice3.jpg"),
    ("rice-egg1.jpg", "rice-egg3.jpg"),
    ("rice-egg1.jpg", "rice-egg4.jpg"),
    ("scrambled-egg1.jpg", "scrambled-eggs2.jpg"),
    ("egg-fried-rice1.jpg", "egg-fried-rice2.jpg"),
    ("egg-fried-rice1.jpg", "egg-fried-rice3.jpg"),
    ("egg-fried-rice1.jpg", "egg-fried-rice4.jpg"),
]

SYSTEM_PROMPT = (
    "You receive before/after meal photos, each detected food item's mask "
    "footprint area in cm2, its food class, and the camera tilt/scale of BOTH "
    "images. The mask areas may be wrong. Estimate the ACTUAL consumed weight "
    "in grams for each food, correcting the mask if needed. Return ONLY valid "
    "JSON:\n"
    '{"items":[{"name":"<food>","intake_g":<number>}],"reasoning":"<short>"}'
)


def coin_info(coin):
    return {
        "tilt_deg": round(float(coin.get("tilt_deg", 0.0) or 0.0), 2),
        "pixels_per_cm": round(float(coin.get("pixels_per_cm", 0.0) or 0.0), 2),
    }


def main() -> int:
    pipe = SingleImagePipeline()
    OUT.mkdir(parents=True, exist_ok=True)
    index = []

    for before_name, after_name in PAIRS:
        pair_id = f"{Path(before_name).stem}__{Path(after_name).stem}"
        pair_dir = OUT / pair_id
        pair_dir.mkdir(parents=True, exist_ok=True)

        before = SRC / before_name
        after = SRC / after_name

        coin_b = CoinDetector.detect_coin(str(before))
        coin_a = CoinDetector.detect_coin(str(after))
        if coin_b.get("pixels_per_cm") is None or coin_a.get("pixels_per_cm") is None:
            print(f"SKIP {pair_id} (coin not found)")
            continue

        res_b = pipe.run(
            str(before), pixels_per_cm=coin_b["pixels_per_cm"],
            coin_ellipse=coin_b.get("ellipse"), save_prefix="before",
            rectify_max_width=2400,
        )
        res_a = pipe.run(
            str(after), pixels_per_cm=coin_a["pixels_per_cm"],
            coin_ellipse=coin_a.get("ellipse"), save_prefix="after",
            rectify_max_width=2400,
        )

        items = []
        for role, res in [("before", res_b), ("after", res_a)]:
            for idx, it in enumerate(res["items"]):
                items.append({
                    "id": f"{role}-{idx}",
                    "name": it["name"],
                    "role": role,
                    "area_cm2": round(float(it["area_cm2"]), 2),
                })

        data = {
            "pair_id": pair_id,
            "before_image": f"{pair_id}_before.jpg",
            "after_image": f"{pair_id}_after.jpg",
            "coins": {"before": coin_info(coin_b), "after": coin_info(coin_a)},
            "items": items,
        }

        shutil.copy2(str(before), pair_dir / data["before_image"])
        shutil.copy2(str(after), pair_dir / data["after_image"])
        (pair_dir / "preprocessing.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        prompt = (
            SYSTEM_PROMPT
            + "\n\nDetected items and both camera calibrations (correct if wrong):\n"
            + json.dumps(
                {"coins": data["coins"], "items": data["items"]},
                ensure_ascii=False, indent=2,
            )
            + "\n\nBefore and after photos are attached. Return JSON only."
        )
        (pair_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        index.append({
            "pair_id": pair_id,
            "before_image": data["before_image"],
            "after_image": data["after_image"],
        })

    (OUT / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(index)} pairs to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
