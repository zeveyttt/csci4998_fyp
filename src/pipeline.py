import cv2
import numpy as np

from configs.settings import COIN_DIAMETER_CM, OUTPUT_DIR
from src.coin_detector import CoinDetector
from src.image_io import imread, imwrite
from src.food_detector import FoodDetector
from src.perspective import PerspectiveRectifier
from src.volume import VolumeCalculator, pixel_area_to_cm2
from src.nutrition import NutritionDB
from src.calories import CalorieCalculator


class SingleImagePipeline:
    def __init__(self, volume_method="area_height",
                 coin_diameter_cm=COIN_DIAMETER_CM):
        self.detector = FoodDetector()
        self.volume = VolumeCalculator(method=volume_method)
        self.db = NutritionDB()
        self.calories = CalorieCalculator(self.db)
        self.rectifier = PerspectiveRectifier(coin_diameter_cm)

    def run(self, image_path, pixels_per_cm, coin_mask=None, coin_ellipse=None,
            save_prefix="result", rectify_max_width=None):
        if pixels_per_cm is None:
            raise ValueError(
                f"No coin detected in {image_path}, so the scale is unknown and "
                "no area can be measured. Put the coin in frame, or select it "
                "manually with CoinDetector.detect_coin_manual()."
            )

        img = imread(image_path)
        if img is None:
            raise FileNotFoundError(image_path)

        # un-tilt the frame BEFORE measuring anything
        rectified = False
        tilt_deg = None
        if coin_ellipse is not None:
            base = self.rectifier.rectify_with_coin_array(
                img, coin_ellipse, max_width=rectify_max_width)
            if base["ok"]:
                img = base["rectified"]
                pixels_per_cm = base["pixels_per_cm"]
                tilt_deg = base["tilt_deg"]
                rectified = True
                coin_mask = self._rectified_coin_mask(base)
                print(f"Rectified to top-down (tilt {tilt_deg:.1f} deg) -> "
                      f"scale {pixels_per_cm:.2f} px/cm; food areas "
                      f"de-foreshortened")
            else:
                print(f"Rectification skipped ({base['reason']}) -- areas stay "
                      f"underestimated by cos(tilt)")
        else:
            print("WARNING: no coin ellipse supplied, so the frame was not "
                  "de-tilted -- food areas are underestimated by cos(tilt) "
                  "(~10% at 25 deg, ~29% at 45 deg)")

        detections = self.detector.detect(img)

        total_calories = 0.0
        total_weight = 0.0
        food_summary = []
        draw_items = []

        h, w = img.shape[:2]

        food_mask = np.zeros((h, w), dtype=np.uint8)

        for det in detections:
            cls_id = det["cls_id"]
            entry = self.db.get_by_class_id(cls_id)
            if entry is None:
                continue  # unknown food, skip

            name, info = entry
            area_cm2 = pixel_area_to_cm2(det["pixel_area"], pixels_per_cm)
            height_cm = self.db.effective_height_cm(info)
            volume_cm3 = self.volume.estimate(area_cm2, height_cm)
            weight_g = volume_cm3 * info["density_g_per_cm3"]
            _, cal, macros = self.calories.calculate(cls_id, weight_g)

            total_calories += cal
            total_weight += weight_g

            food_summary.append({
                "name": name,
                "area_cm2": area_cm2,
                "volume_cm3": volume_cm3,
                "weight_g": weight_g,
                "calories": cal,
                "macros": macros,
                "cls_id": cls_id,
            })

            M = cv2.moments(det["contour"])
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = det["contour"][0]  # fallback

            draw_items.append({
                "contour": det["contour"],
                "centroid": (cx, cy),
                "name": name,
                "weight_g": weight_g,
                "calories": cal,
            })

            cv2.fillPoly(food_mask, [det["contour"]], 255)

        display = self._render(img, draw_items, total_calories)
        self._save(display, food_mask, coin_mask, save_prefix)

        return {
            "total_calories": total_calories,
            "total_weight": total_weight,
            "items": food_summary,
            "rectified": rectified,
            "tilt_deg": tilt_deg,
            "pixels_per_cm": pixels_per_cm,
        }

    def _rectified_coin_mask(self, base):
        """
        The coin as a circle in the rectified frame.

        The caller's `coin_mask` is in source coordinates and no longer lines up
        after the warp, but after rectification the coin *is* a circle of radius
        `a` about the warped centre -- so the debug artefact stays meaningful
        rather than being dropped or silently wrong.
        """
        ellipse = base["ellipse"]
        (cx, cy), = PerspectiveRectifier.transform_points(
            base["matrix"], [ellipse["centre"]])
        a = ellipse["a"] * base["output_scale"]
        h, w = base["rectified"].shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (int(round(cx)), int(round(cy))),
                   int(round(a)), 255, -1)
        return mask

    # def _render(self, img, summary, total_cal):
    #     vis = img.copy()
    #     for item in summary:
    #         pass  # optional: draw label at centroid
    #     cv2.putText(vis, f"Total: {total_cal:.0f} kcal",
    #                 (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    #     return 
    
    def _render(self, img, draw_items, total_cal):
        vis = img.copy()
        h, w = vis.shape[:2]

        s = max(1.0, w / 1500.0)
        label_scale  = 0.7 * s
        label_thick  = max(2, int(round(2 * s)))
        banner_scale = 1.2 * s
        banner_thick = max(3, int(round(3 * s)))
        pad          = int(round(12 * s))
        font         = cv2.FONT_HERSHEY_SIMPLEX

        if draw_items:
            overlay = vis.copy()
            for item in draw_items:
                cv2.drawContours(overlay, [item["contour"]], -1, (0, 255, 0), -1)
            vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)

        for item in draw_items:
            contour = item["contour"]
            x, y = item["centroid"]

            cv2.drawContours(vis, [contour], -1, (0, 255, 0), label_thick)

            label1 = item["name"]
            label2 = f"{item['weight_g']:.0f}g / {item['calories']:.0f}kcal"

            (w1, h1), _ = cv2.getTextSize(label1, font, label_scale, label_thick)
            (w2, h2), _ = cv2.getTextSize(label2, font, label_scale, label_thick)
            box_w = max(w1, w2) + 2 * pad
            box_h = h1 + h2 + 3 * pad

            box_w = min(box_w, w)

            bx = max(0, min(w - box_w, x - box_w // 2))
            by = y - box_h - pad
            if by < 0:
                by = y + pad
            by = max(0, min(h - box_h, by))

            cv2.rectangle(vis, (bx, by), (bx + box_w, by + box_h),
                          (0, 0, 0), -1)
            cv2.putText(vis, label1, (bx + pad, by + h1 + pad),
                        font, label_scale, (0, 255, 0), label_thick, cv2.LINE_AA)
            cv2.putText(vis, label2, (bx + pad, by + h1 + h2 + 2 * pad),
                        font, label_scale, (255, 255, 255), label_thick, cv2.LINE_AA)

            if by < y:
                cv2.line(vis, (x, by + box_h), (x, y), (0, 255, 0), 1, cv2.LINE_AA)
            else:
                cv2.line(vis, (x, by), (x, y), (0, 255, 0), 1, cv2.LINE_AA)

        banner = f"Total: {total_cal:.0f} kcal"
        (tw, th), _ = cv2.getTextSize(banner, font, banner_scale, banner_thick)
        cv2.rectangle(vis, (10, 10),
                      (10 + tw + 2 * pad, 10 + th + 2 * pad), (0, 0, 0), -1)
        cv2.putText(vis, banner, (10 + pad, 10 + pad + th),
                    font, banner_scale, (0, 255, 255), banner_thick, cv2.LINE_AA)

        return vis

    def _save(self, display, food_mask, coin_mask, prefix):
        imwrite(str(OUTPUT_DIR / f"{prefix}_result.jpg"), display)
        imwrite(str(OUTPUT_DIR / f"{prefix}_food_mask.png"), food_mask)
        if coin_mask is not None:
            imwrite(str(OUTPUT_DIR / f"{prefix}_coin_mask.png"), coin_mask)
