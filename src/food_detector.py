import cv2
import numpy as np
from ultralytics import YOLO

from configs.settings import CONF_THRESHOLD, MASK_THRESHOLD, YOLOV8_MODEL

_MIN_AREA_FRAC = 0.0005
_MAX_AREA_FRAC = 0.45

class FoodDetector:
    def __init__(self, weights=YOLOV8_MODEL):
        self.model = YOLO(str(weights))

    def detect(self, image):
        """
        Detect food instances in `image`
        Returns list of detections:
          [{"cls_id": int, "contour": np.ndarray, "pixel_area": float}, ...]
        """
        results = self.model(image, conf=CONF_THRESHOLD, verbose=False)[0]

        if results.masks is None:
            return []

        h, w = image.shape[:2]
        image_area = h * w

        detections = []
        for i, poly in enumerate(results.masks.xy):
            cls_id = int(results.boxes[i].cls.item())
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
            mask = cv2.erode(
                mask,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                iterations=2,
            )

            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            pixel_area = float(cv2.contourArea(contour))
            if pixel_area < _MIN_AREA_FRAC * image_area:
                continue
            if pixel_area > _MAX_AREA_FRAC * image_area:
                continue

            detections.append({
                "cls_id": cls_id,
                "contour": contour,
                "pixel_area": pixel_area,
            })

        largest_by_class = {}
        for det in detections:
            cls_id = det["cls_id"]
            if cls_id not in largest_by_class or det["pixel_area"] > largest_by_class[cls_id]["pixel_area"]:
                largest_by_class[cls_id] = det

        return list(largest_by_class.values())

    @staticmethod
    def centroid(contour):
        M = cv2.moments(contour)
        if M["m00"] == 0:
            return None
        return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
