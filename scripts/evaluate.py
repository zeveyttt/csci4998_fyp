"""Evaluate estimated weight / intake against weighed ground truth.

Reads data/raw/evaluation.csv and runs the calibrated fixed-height pipeline:

    kind,image1,image2,item,weight_g,intake_g
    single,egg1.jpg,,egg,64.5,
    pair,veg-egg.jpg,veg-egg2.jpg,egg,,30.1

Writes output/evaluation_results.csv.
"""

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import DATA_RAW, OUTPUT_DIR
from src.coin_detector import CoinDetector
from src.meal_session import MealSessionPipeline
from src.pipeline import SingleImagePipeline

EVAL_CSV = DATA_RAW / "evaluation.csv"

_single = None
_pair = None


def get_single() -> SingleImagePipeline:
    global _single
    if _single is None:
        _single = SingleImagePipeline()
    return _single


def get_pair() -> MealSessionPipeline:
    global _pair
    if _pair is None:
        _pair = MealSessionPipeline(coin_mode="auto")
    return _pair


def estimate_single(image_path: Path) -> dict:
    coin = CoinDetector.detect_coin(str(image_path))
    if coin.get("pixels_per_cm") is None:
        raise ValueError(f"no coin detected in {image_path.name}")
    return get_single().run(
        str(image_path),
        pixels_per_cm=coin["pixels_per_cm"],
        coin_mask=coin.get("coin_mask"),
        coin_ellipse=coin.get("ellipse"),
        save_prefix=f"eval_{image_path.stem}",
    )


def sum_item(items, name, key="weight_g"):
    return sum(it[key] for it in items if it["name"] == name)


def main() -> int:
    with open(EVAL_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results = []
    for row in rows:
        kind = (row.get("kind") or "").strip()
        item = (row.get("item") or "").strip()
        try:
            if kind == "single":
                image = DATA_RAW / row["image1"].strip()
                true = float(row["weight_g"])
                res = estimate_single(image)
                est = sum_item(res.get("items", []), item)
                label = f"single {row['image1']}"
            elif kind == "pair":
                before = DATA_RAW / row["image1"].strip()
                after = DATA_RAW / row["image2"].strip()
                true = float(row["intake_g"])
                res = get_pair().run(str(before), str(after))
                est = sum_item(res.get("items", []), item, key="intake_g")
                label = f"pair {row['image1']}->{row['image2']}"
            else:
                continue

            error = (est - true) / true * 100 if true else 0.0
            results.append({
                "kind": kind,
                "image": label,
                "item": item,
                "true_g": true,
                "estimated_g": round(est, 1),
                "error_pct": round(error, 1),
            })
            print(f"{label:28s} {item:6s} | true {true:6.1f} g | "
                  f"est {est:6.1f} g | err {error:+6.1f}%")
        except Exception as exc:
            print(f"[skip] {kind} {row.get('image1')}: {exc}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "evaluation_results.csv"
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["kind", "image", "item", "true_g",
                           "estimated_g", "error_pct"]
        )
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
