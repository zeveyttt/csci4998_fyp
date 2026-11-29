import os
import sys

import cv2
import numpy as np

# allow `python src/coin_detector.py ...` as well as `import src.coin_detector`
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.image_io import imread


class CoinDetector:
    # Manual coin detection
    @staticmethod
    def detect_coin_manual(image_path, coin_diameter_cm=2.55, target_w=1000):
        """
        Click the coin centre and 3 points on its rim; measure the scale from the
        tilted-disc geometry.
        """
        from src.perspective import PerspectiveRectifier

        rect = PerspectiveRectifier(coin_diameter_cm)
        ellipse = rect.detect_coin_ellipse_manual(image_path, target_w=target_w)
        if ellipse is None:
            print("Manual coin selection cancelled.")
            return CoinDetector._empty_result()
        return CoinDetector._build_ellipse_result(image_path, ellipse,
                                                  coin_diameter_cm, "manual")

    # Automatic coin detection
    @staticmethod
    def detect_coin(image_path, coin_diameter_cm=2.55, target_w=1000):
        img = imread(image_path)
        if img is None:
            print("Cannot read image")
            return CoinDetector._empty_result()
        return CoinDetector.detect_coin_from_array(img, coin_diameter_cm, target_w)

    @staticmethod
    def hough_circle_candidates(gray_small, min_frac=0.02, max_frac=0.12, param2=20):
        """
        Hough circle candidates in an ALREADY-DOWNSCALED greyscale image.
        """
        sh, sw = gray_small.shape[:2]
        blurred = cv2.GaussianBlur(gray_small, (9, 9), 2)

        min_radius = max(4, int(min(sh, sw) * min_frac))
        max_radius = max(min_radius + 1, int(min(sh, sw) * max_frac))

        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1,
                                   minDist=sw // 6, param1=100, param2=param2,
                                   minRadius=min_radius, maxRadius=max_radius)
        if circles is None:
            return np.empty((0, 3), dtype=np.float64)
        return np.asarray(circles[0], dtype=np.float64)

    @staticmethod
    def detect_coin_from_array(img, coin_diameter_cm=2.55, target_w=1000):
        """
        Same as detect_coin but takes an already-loaded BGR image.
        """
        from src.perspective import PerspectiveRectifier

        rect = PerspectiveRectifier(coin_diameter_cm)
        ellipse = rect.detect_coin_ellipse_auto(img, target_w=max(target_w, 1200))
        if ellipse is not None:
            return CoinDetector._build_ellipse_result_array(
                img, ellipse, coin_diameter_cm, "auto")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        scale = target_w / w if w > target_w else 1.0
        small = (cv2.resize(gray, (int(w * scale), int(h * scale)),
                            interpolation=cv2.INTER_AREA) if scale < 1.0 else gray)

        candidates = CoinDetector.hough_circle_candidates(small)
        if len(candidates) == 0:
            print("Coin not detected")
            return CoinDetector._empty_result()

        expected_r = 0.07 * min(small.shape[:2])
        best = min(candidates, key=lambda c: abs(c[2] - expected_r))
        result = CoinDetector._build_result(img, int(best[0] / scale),
                                            int(best[1] / scale),
                                            int(best[2] / scale),
                                            2 * int(best[2] / scale) / coin_diameter_cm)
        result["tilt_corrected"] = False
        result["method"] = "hough-circle-fallback"
        print("Auto coin: ellipse fit failed, falling back to circular estimate "
              "(scale will be biased by the camera angle)")
        return result

    @staticmethod
    def _ellipse_mask(img, ellipse):
        """Filled mask of the fitted coin ellipse."""
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        t = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
        phi = np.radians(ellipse["angle"])
        ex, ey = ellipse["a"] * np.cos(t), ellipse["b"] * np.sin(t)
        cx, cy = ellipse["centre"]
        xs = cx + ex * np.cos(phi) - ey * np.sin(phi)
        ys = cy + ex * np.sin(phi) + ey * np.cos(phi)
        poly = np.column_stack([xs, ys]).round().astype(np.int32)
        cv2.fillPoly(mask, [poly], 255)
        return mask

    @staticmethod
    def _build_ellipse_result_array(img, ellipse, coin_diameter_cm, method):
        """
        Result dict for an ellipse fit.  `pixels_per_cm` is the tilt-corrected
        scale, and `tilt_corrected` is True so callers never have to guess which
        of the two scales they are holding.
        """
        a = float(ellipse["a"])
        pixels_per_cm = 2.0 * a / coin_diameter_cm
        tilt = ellipse["tilt_deg"]
        print(f"{method.capitalize()} coin: a={a:.1f} b={ellipse['b']:.1f} px "
              f"(tilt {tilt:.1f} deg) -> scale {pixels_per_cm:.2f} px/cm "
              f"[tilt-corrected]")
        return {
            "pixels_per_cm": pixels_per_cm,
            "center": ellipse["centre"],
            "radius_px": a,
            "coin_mask": CoinDetector._ellipse_mask(img, ellipse),
            "ellipse": ellipse,
            "tilt_deg": tilt,
            "tilt_corrected": True,
            "method": method,
        }

    @staticmethod
    def _build_ellipse_result(image_path, ellipse, coin_diameter_cm, method):
        img = imread(image_path)
        if img is None:
            print(f"Cannot read image: {image_path}")
            return CoinDetector._empty_result()
        return CoinDetector._build_ellipse_result_array(
            img, ellipse, coin_diameter_cm, method)

    # Return types
    @staticmethod
    def _build_result(img, cx, cy, radius_px, pixels_per_cm):
        h, w = img.shape[:2]
        coin_mask = np.zeros((h, w), dtype=np.uint8)
        if pixels_per_cm is not None:
            cv2.circle(coin_mask, (cx, cy), radius_px, 255, -1)
        return {
            "pixels_per_cm": pixels_per_cm,
            "center": (cx, cy) if pixels_per_cm else None,
            "radius_px": radius_px if pixels_per_cm else None,
            "coin_mask": coin_mask,
        }

    @staticmethod
    def _empty_result():
        return {"pixels_per_cm": None, "center": None,
                "radius_px": None, "coin_mask": None}

    # Test
if __name__ == "__main__":
    import sys
    import time
    image_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/orange.jpg"

    def show_mask(image_path, mask, window_name, max_w=1000):
        img = imread(image_path)
        vis = img.copy()
        vis[mask == 255] = (255, 0, 0)   # blue overlay (BGR)

        h, w = vis.shape[:2]
        if w > max_w:
            scale = max_w / w
            vis = cv2.resize(vis, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)

        cv2.imshow(window_name, vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # Manual test
    print("=" * 50)
    print("TEST 1: Manual detection")
    print("=" * 50)
    print("Click the coin CENTRE first, then 3 points around its RIM")
    print("(any 3, spread out -- together they fix the ellipse).")
    print("Right-click or press ESC to cancel.")
    t0 = time.time()
    r_manual = CoinDetector.detect_coin_manual(image_path)
    print(f"[TIME] manual: {time.time() - t0:.2f}s")
    if r_manual["pixels_per_cm"] is not None:
        print(f"PASS: scale={r_manual['pixels_per_cm']:.2f} px/cm, "
              f"center={r_manual['center']}, "
              f"a={r_manual['radius_px']:.1f}px, "
              f"tilt={r_manual['tilt_deg']:.1f} deg")

        show_mask(image_path, r_manual["coin_mask"],
                  "Manual coin mask (ESC to continue)")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("FAIL: manual detection returned None")
    print("=" * 50)
    print("TEST 2: Auto detection")
    print("=" * 50)
    t0 = time.time()
    r = CoinDetector.detect_coin(image_path)
    print(f"[TIME] auto: {time.time() - t0:.2f}s")
    if r["pixels_per_cm"] is not None:
        print(f"PASS: scale={r['pixels_per_cm']:.2f} px/cm, "
              f"center={r['center']}, "
              f"a={r['radius_px']:.1f}px, "
              f"tilt={r.get('tilt_deg', 0.0):.1f} deg"
              + ("" if r.get("tilt_corrected") else "  [NOT tilt-corrected]"))
        show_mask(image_path, r["coin_mask"], "Auto coin mask (ESC to continue)")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("FAIL: auto detection returned None")
        
    print("=" * 50)
    print("TEST 3: Manual vs Auto consistency")
    print("=" * 50)
    r_auto = CoinDetector.detect_coin(image_path)
    if r_manual["pixels_per_cm"] and r_auto["pixels_per_cm"]:
        diff = abs(r_manual["pixels_per_cm"] - r_auto["pixels_per_cm"])
        pct = diff / r_auto["pixels_per_cm"] * 100
        print(f"manual={r_manual['pixels_per_cm']:.2f}, "
              f"auto={r_auto['pixels_per_cm']:.2f}, diff={pct:.1f}%")
        print("PASS" if pct < 10 else "WARN: >10% difference")
    else:
        print("SKIP: one of the detections failed")