"""Re-run 3 mixed pairs and report per-item (separated) intake weights."""

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import llm_two_angle_probe as P
from configs import settings
from src.coin_detector import CoinDetector
from src.llm import build_llm
from src.pipeline import SingleImagePipeline

TEST_DIR = Path(r"C:\Users\User\OneDrive - The Chinese University of Hong Kong\桌面\test_img\with coin")

TRUTH = {
    ("apple-banana1-1.jpg", "apple-banana1-3.jpg"): {"apple": 28.0, "banana": 25.3},
    ("veg-egg.jpg", "veg-egg3.jpg"): {"veg": 33.4, "egg": 30.1},
    ("rice-egg1.jpg", "rice-egg4.jpg"): {"egg": 29.3, "rice": 67.1},
}


def main() -> int:
    llm = build_llm(settings)
    pipe = SingleImagePipeline()
    rows = []
    for (b, a), truth in TRUTH.items():
        before = TEST_DIR / b
        after = TEST_DIR / a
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

        items = []
        for role, res in [("before", res_b), ("after", res_a)]:
            for idx, it in enumerate(res["items"]):
                items.append({
                    "id": f"{role}-{it['cls_id']}-{idx}",
                    "name": it["name"],
                    "role": role,
                    "area_cm2": round(float(it["area_cm2"]), 2),
                })
        coins = {"before": P.coin_info(coin_b), "after": P.coin_info(coin_a)}

        parsed = P.call_llm(llm, P.build_prompt(coins, items),
                            [str(before), str(after)])
        print("=" * 60)
        print(f"{b} -> {a}")
        print("  pipeline classes:", sorted({it['name'] for it in items}))
        if parsed is None:
            print("  LLM failed to return valid JSON")
            print("  truth:", truth)
            rows.append({"pair": f"{b} -> {a}", "item": "(failed)",
                         "intake_g": None, "truth": str(truth)})
            continue
        for it in parsed.get("items", []) or []:
            print(f"  LLM: {it.get('name')} = {it.get('intake_g')} g")
            rows.append({"pair": f"{b} -> {a}", "item": it.get("name"),
                         "intake_g": it.get("intake_g"), "truth": ""})
        print("  truth:", truth)
        rows.append({"pair": f"{b} -> {a}", "item": "(truth)",
                     "intake_g": None, "truth": str(truth)})
    out = settings.OUTPUT_DIR / "llm_separated_results.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair", "item", "intake_g", "truth"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
