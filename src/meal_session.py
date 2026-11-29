import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import COIN_DIAMETER_CM
from src.pipeline import SingleImagePipeline
from src.coin_detector import CoinDetector


class MealSessionPipeline:
    def __init__(self, coin_mode="manual", volume_method="area_height",
                 coin_diameter_cm=COIN_DIAMETER_CM,
                 save_prefix_before="before", save_prefix_after="after",
                 rectify_max_width=None):
        if coin_mode not in ("manual", "auto"):
            raise ValueError(
                f"Unknown coin_mode {coin_mode!r}; expected 'manual' or 'auto'.")

        self.pipeline = SingleImagePipeline(
            volume_method=volume_method,
            coin_diameter_cm=coin_diameter_cm,
        )
        self.coin_mode = coin_mode
        self.coin_diameter_cm = coin_diameter_cm
        self.save_prefix_before = save_prefix_before
        self.save_prefix_after = save_prefix_after
        self.rectify_max_width = rectify_max_width

    def _detect_before_coin(self, image_path):
        if self.coin_mode == "manual":
            return CoinDetector.detect_coin_manual(
                image_path, self.coin_diameter_cm)
        return CoinDetector.detect_coin(image_path, self.coin_diameter_cm)

    def run(self, before_img_path, after_img_path):
        # 1. Use the same scale
        coin_before = self._detect_before_coin(before_img_path)
        if coin_before["pixels_per_cm"] is None:
            raise ValueError("Cannot find coin")

        ellipse_before = coin_before.get("ellipse")
        if ellipse_before is None:
            print("No ellipse in the pre-meal image")

        # 2. Estimate food volume before the meal
        res_before = self.pipeline.run(
            before_img_path,
            pixels_per_cm=coin_before["pixels_per_cm"],
            coin_mask=coin_before.get("coin_mask"),
            coin_ellipse=ellipse_before,
            save_prefix=self.save_prefix_before,
            rectify_max_width=self.rectify_max_width,
        )

        # 3. Estimate food volume after the meal (force reusing the pre-meal ellipse!)
        res_after = self.pipeline.run(
            after_img_path,
            pixels_per_cm=res_before["pixels_per_cm"],
            coin_ellipse=ellipse_before,
            save_prefix=self.save_prefix_after,
            rectify_max_width=self.rectify_max_width,
        )

        result = self._calculate_intake(res_before, res_after)
        result.update({
            "pixels_per_cm": res_before["pixels_per_cm"],
            "rectified": bool(res_before["rectified"] and res_after["rectified"]),
            "tilt_deg": res_before["tilt_deg"],
            "before_total_calories": res_before["total_calories"],
            "after_total_calories": res_after["total_calories"],
        })
        return result

    @staticmethod
    def _aggregate_by_class(items):
        # Aggregate multiple items of the same class may appear in the same image
        by_cls = {}
        for item in items:
            agg = by_cls.get(item["cls_id"])
            if agg is None:
                by_cls[item["cls_id"]] = {
                    "name": item["name"],
                    "weight_g": item["weight_g"],
                    "calories": item["calories"],
                }
            else:
                agg["weight_g"] += item["weight_g"]
                agg["calories"] += item["calories"]
        return by_cls

    def _calculate_intake(self, res_before, res_after):
        before_by_cls = self._aggregate_by_class(res_before["items"])
        after_by_cls = self._aggregate_by_class(res_after["items"])

        intake_summary = []
        total_intake_cal = 0.0

        for cls_id, b_item in before_by_cls.items():
            name = b_item["name"]
            b_weight = b_item["weight_g"]
            b_cal = b_item["calories"]

            a_item = after_by_cls.pop(cls_id, None)
            if a_item is None:
                a_weight = 0.0
                a_cal = 0.0
            else:
                a_weight = a_item["weight_g"]
                a_cal = a_item["calories"]

            # Calculate intake
            intake_g = max(0.0, b_weight - a_weight)
            intake_cal = max(0.0, b_cal - a_cal)

            # If the after weight is greater than before weight
            if a_weight > b_weight * 1.05:
                print(f"Warn: {name} weight of after-meal larger than befor-meal")

            intake_summary.append({
                "name": name,
                "before_g": b_weight,
                "after_g": a_weight,
                "intake_g": intake_g,
                "intake_calories": intake_cal,
            })
            total_intake_cal += intake_cal

        # Deal with food that appears after the meal
        for a_item in after_by_cls.values():
            print(f"Warn: after-meal image appears {a_item['name']}, which is not in pre-meal image")

        return {
            "total_intake_calories": total_intake_cal,
            "items": intake_summary,
        }
