"""Make a clean segmentation figure: rectified | overlay | binary mask."""

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import OUTPUT_DIR
from src.coin_detector import CoinDetector
from src.food_detector import FoodDetector
from src.image_io import imread, imwrite
from src.nutrition import NutritionDB
from src.perspective import PerspectiveRectifier


def resize_h(img, h):
    s = h / img.shape[0]
    return cv2.resize(img, (int(img.shape[1] * s), h), interpolation=cv2.INTER_AREA)


def main(argv) -> int:
    if not argv:
        print("usage: python scripts/make_segmentation_figure.py <image>")
        return 2
    path = argv[0]
    stem = Path(path).stem

    img = imread(path)
    coin = CoinDetector.detect_coin(path)
    if coin.get("ellipse") is None:
        print("no coin ellipse detected")
        return 1

    base = PerspectiveRectifier().rectify_with_coin_array(
        img, coin["ellipse"], max_width=2000
    )
    rimg = base["rectified"]
    dets = FoodDetector().detect(rimg)
    db = NutritionDB()

    mask = np.zeros(rimg.shape[:2], dtype=np.uint8)
    fill = rimg.copy()
    for d in dets:
        cv2.fillPoly(mask, [d["contour"]], 255)
        cv2.fillPoly(fill, [d["contour"]], (0, 255, 0))
    vis = cv2.addWeighted(fill, 0.4, rimg, 0.6, 0)

    for d in dets:
        cv2.drawContours(vis, [d["contour"]], -1, (0, 0, 255), 2)
        entry = db.get_by_class_id(d["cls_id"])
        name = entry[0] if entry else str(d["cls_id"])
        m = cv2.moments(d["contour"])
        if m["m00"]:
            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
            cv2.putText(vis, name, (cx - 20, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    panel = np.hstack([
        resize_h(rimg, 600),
        resize_h(vis, 600),
        resize_h(mask_bgr, 600),
    ])

    out_dir = OUTPUT_DIR / "seg_figure"
    out_dir.mkdir(parents=True, exist_ok=True)
    imwrite(str(out_dir / f"{stem}_rectified.jpg"), rimg)
    imwrite(str(out_dir / f"{stem}_overlay.jpg"), vis)
    imwrite(str(out_dir / f"{stem}_mask.png"), mask)
    imwrite(str(out_dir / f"{stem}_panel.jpg"), panel)
    print(f"detections: {len(dets)}")
    for d in dets:
        entry = db.get_by_class_id(d["cls_id"])
        print(f"  cls {d['cls_id']} = {entry[0] if entry else '?'}  area {int(d['pixel_area'])}")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
