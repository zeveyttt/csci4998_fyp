import os
import sys

import cv2
import numpy as np

# allow `python src/perspective.py ...` as well as `python -m src.perspective`
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.settings import COIN_DIAMETER_CM
from src.image_io import imread, imwrite

# ellipse-fit guard rails
_OUTLIER_ITERS = 3
_OUTLIER_KEEP = 0.80
_MIN_RATIO = 0.35
_MIN_RIM_POINTS = 40
_MIN_COVERAGE = 0.60
_ANGULAR_BINS = 36

# rim sampling
_N_RAYS = 360
_RAY_LO = 0.15
_RAY_HI = 2.60                
_EDGE_BAND = 0.14
_MIN_ALIGN = 0.70

_RANSAC_ITERS = 400
_RANSAC_TOL = 0.10
_FIT_ROUNDS = 3
_REFINE_LO = 0.60
_REFINE_HI = 1.70
_MAX_CENTRE_SHIFT = 1.5
_MAX_A_OVER_SEED = 3.0


class PerspectiveRectifier:
    """Fit a coin ellipse, build the rectifying homography, warp the image."""

    def __init__(self, coin_diameter_cm=COIN_DIAMETER_CM):
        self.coin_diameter_cm = coin_diameter_cm

    # geometry helpers
    @staticmethod
    def tilt_from_axes(a, b):
        """Camera tilt in degrees from the plane normal, given ellipse axes."""
        ratio = np.clip(b / a, 0.0, 1.0)
        return float(np.degrees(np.arccos(ratio)))

    @staticmethod
    def normalise_axes(w_ax, h_ax, angle):
        """
        cv2.fitEllipse / minAreaRect return full axis lengths in no particular
        order.  Normalise to (a, b, angle) with a >= b and `angle` the
        orientation of the *major* axis in degrees (0-180, image axes).
        """
        if w_ax >= h_ax:
            a, b, major = w_ax / 2.0, h_ax / 2.0, angle
        else:
            a, b, major = h_ax / 2.0, w_ax / 2.0, angle + 90.0
        return float(a), float(b), float(major % 180.0)

    @staticmethod
    def ellipse_polygon(centre, a, b, angle, n=180):
        """Polygon outline of an ellipse, as int32 points (for drawing/tests)."""
        phi = np.radians(angle)
        t = np.linspace(0.0, 2.0 * np.pi, n)
        ex, ey = a * np.cos(t), b * np.sin(t)
        xs = centre[0] + ex * np.cos(phi) - ey * np.sin(phi)
        ys = centre[1] + ex * np.sin(phi) + ey * np.cos(phi)
        return np.column_stack([xs, ys]).astype(np.int32)

    def rectify_matrix(self, cx, cy, a, b, angle_deg):
        if b <= 0 or a <= 0:
            raise ValueError(f"degenerate ellipse: a={a}, b={b}")

        s = a / float(b)                       # stretch along the minor axis
        phi = np.radians(angle_deg)
        cos_p, sin_p = np.cos(phi), np.sin(phi)
        rot = np.array([[cos_p, -sin_p], [sin_p, cos_p]])
        rot_inv = np.array([[cos_p, sin_p], [-sin_p, cos_p]])

        linear = rot @ np.diag([1.0, s]) @ rot_inv

        M = np.eye(3, dtype=np.float64)
        M[:2, :2] = linear
        centre = np.array([cx, cy], dtype=np.float64)
        M[:2, 2] = centre - linear @ centre
        return M

    @staticmethod
    def ellipse_from_centre_and_points(centre, points):
        pts = np.asarray(points, dtype=np.float64)
        if len(pts) < 3:
            return None

        d = pts - np.asarray(centre, dtype=np.float64)
        lhs = np.column_stack([d[:, 0] ** 2, 2 * d[:, 0] * d[:, 1], d[:, 1] ** 2])
        rhs = np.ones(len(pts))
        try:
            (A, B, C), *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
        except np.linalg.LinAlgError:
            return None

        Q = np.array([[A, B], [B, C]], dtype=np.float64)
        evals, evecs = np.linalg.eigh(Q)       # ascending eigenvalues
        if np.any(evals <= 0):
            return None                        # not an ellipse
        semi = 1.0 / np.sqrt(evals)            # semi = 1/sqrt(lambda)
        if not np.all(np.isfinite(semi)):
            return None

        # 1/sqrt is decreasing, so the ascending eigenvalues give *descending*
        # semi-axes: semi[0] is the major axis and its eigenvector is column 0.
        a, b = float(semi[0]), float(semi[1])
        vx, vy = evecs[:, 0]
        angle = float(np.degrees(np.arctan2(vy, vx)) % 180.0)
        return a, b, angle

    # coin ellipse detection
    @staticmethod
    def _rim_coverage(fit, pts, n_bins=_ANGULAR_BINS, tol=_EDGE_BAND):
        if len(pts) < 5:
            return 0.0
        resid = np.abs(PerspectiveRectifier._conic_residual(pts, fit))
        on = np.asarray(pts)[resid < tol]
        if len(on) < 5:
            return 0.0

        (cx, cy), (w_ax, h_ax), ang = fit
        a_, b_, ang_ = PerspectiveRectifier.normalise_axes(w_ax, h_ax, ang)
        phi = np.radians(ang_)
        cos_p, sin_p = np.cos(phi), np.sin(phi)
        d = on.astype(np.float64) - np.array([cx, cy])
        xr = d[:, 0] * cos_p + d[:, 1] * sin_p
        yr = -d[:, 0] * sin_p + d[:, 1] * cos_p
        theta = np.arctan2(yr / max(b_, 1e-6), xr / max(a_, 1e-6))
        bins = ((theta + np.pi) / (2.0 * np.pi) * n_bins).astype(int) % n_bins
        return float(len(np.unique(bins)) / n_bins)

    @staticmethod
    def _conic_residual(pts, fit):
        (cx, cy), (w_ax, h_ax), ang = fit
        A, B = max(w_ax, 1e-6) / 2.0, max(h_ax, 1e-6) / 2.0
        t = np.radians(ang)
        d = np.asarray(pts, dtype=np.float64) - np.array([cx, cy])
        xr = d[:, 0] * np.cos(t) + d[:, 1] * np.sin(t)
        yr = -d[:, 0] * np.sin(t) + d[:, 1] * np.cos(t)
        return (xr / A) ** 2 + (yr / B) ** 2 - 1.0

    @staticmethod
    def _gradients(gray):
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=5)
        return np.hypot(gx, gy), gx, gy

    @staticmethod
    def _rim_alignment(pts, fit, gx, gy):
        (cx, cy), (w_ax, h_ax), ang = fit
        a_, b_, ang_ = PerspectiveRectifier.normalise_axes(w_ax, h_ax, ang)
        phi = np.radians(ang_)
        cos_p, sin_p = np.cos(phi), np.sin(phi)

        d = np.asarray(pts, dtype=np.float64) - np.array([cx, cy])
        xr = d[:, 0] * cos_p + d[:, 1] * sin_p
        yr = -d[:, 0] * sin_p + d[:, 1] * cos_p

        # outward normal of (x/a)^2 + (y/b)^2 = 1, rotated back into image axes
        nx, ny = xr / (a_ ** 2), yr / (b_ ** 2)
        nrm = np.hypot(nx, ny) + 1e-9
        NX = (nx * cos_p - ny * sin_p) / nrm
        NY = (nx * sin_p + ny * cos_p) / nrm

        xs = np.asarray(pts)[:, 0].astype(int)
        ys = np.asarray(pts)[:, 1].astype(int)
        gxs, gys = gx[ys, xs], gy[ys, xs]
        gnm = np.hypot(gxs, gys) + 1e-9
        return np.abs(NX * gxs / gnm + NY * gys / gnm)

    def _rim_points_by_rays(self, mag, centre, r_lo, r_hi, n_rays=_N_RAYS):
        rs = np.arange(r_lo, r_hi, 1.0)
        if len(rs) < 3:
            return np.empty((0, 2), dtype=np.float32)
        phi = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
        P, R = np.meshgrid(phi, rs, indexing="ij")
        X = (centre[0] + R * np.cos(P)).astype(np.float32)
        Y = (centre[1] + R * np.sin(P)).astype(np.float32)
        samp = cv2.remap(mag, X, Y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
        # smooth along the ray so one noisy pixel cannot win the peak
        samp = cv2.GaussianBlur(samp, (1, 5), 0)

        idx = np.argmax(samp, axis=1)
        strength = samp[np.arange(n_rays), idx]
        rr = rs[idx]

        # keep only rays with a confident peak; the rest are flat background
        floor = 0.25 * np.percentile(strength, 90)
        keep = strength > max(floor, 1.0)
        px = centre[0] + rr[keep] * np.cos(phi[keep])
        py = centre[1] + rr[keep] * np.sin(phi[keep])
        return np.column_stack([px, py]).astype(np.float32)

    def _ransac_ellipse(self, pts, a_min, a_max, iters=_RANSAC_ITERS,
                        tol=_RANSAC_TOL):
        n = len(pts)
        if n < 6:
            return None
        rng = np.random.default_rng(0)
        best = None
        for _ in range(iters):
            sample = pts[rng.choice(n, 6, replace=False)]
            try:
                fit = cv2.fitEllipse(sample)
            except cv2.error:
                continue
            a_, b_, _ = self.normalise_axes(fit[1][0], fit[1][1], fit[2])
            if not (a_min <= a_ <= a_max):
                continue
            if b_ / a_ < _MIN_RATIO:
                continue
            score = int((np.abs(self._conic_residual(pts, fit)) < tol).sum())
            if best is None or score > best[0]:
                best = (score, fit)
        return best

    @staticmethod
    def _trim_balanced(pts, fit, keep_frac, n_bins=_ANGULAR_BINS):
        (cx, cy), (w_ax, h_ax), ang = fit
        a_, b_, ang_ = PerspectiveRectifier.normalise_axes(w_ax, h_ax, ang)

        phi = np.radians(ang_)
        cos_p, sin_p = np.cos(phi), np.sin(phi)
        d = np.asarray(pts, dtype=np.float64) - np.array([cx, cy])
        xr = d[:, 0] * cos_p + d[:, 1] * sin_p
        yr = -d[:, 0] * sin_p + d[:, 1] * cos_p
        theta = np.arctan2(yr / max(b_, 1e-6), xr / max(a_, 1e-6))

        poly = PerspectiveRectifier.ellipse_polygon(fit[0], a_, b_, ang_)
        resid = np.abs(np.array([
            cv2.pointPolygonTest(poly, (float(px), float(py)), True)
            for px, py in pts
        ]))

        bins = ((theta + np.pi) / (2.0 * np.pi) * n_bins).astype(int) % n_bins
        keep = []
        for b_idx in range(n_bins):
            idx = np.nonzero(bins == b_idx)[0]
            if len(idx) == 0:
                continue
            take = max(1, int(round(len(idx) * keep_frac)))
            keep.extend(idx[np.argsort(resid[idx])[:take]].tolist())
        return np.asarray(pts, dtype=np.float32)[sorted(keep)]

    def fit_coin_ellipse(self, gray, centre, radius_px=None, seed=None):
        if seed is not None:
            seed_centre = centre
            rough = max(float(seed[0]), float(seed[1]))
        elif radius_px is not None and radius_px >= 4:
            seed_centre = centre
            rough = float(radius_px)
        else:
            return None

        if rough < 4:
            return None

        h, w = gray.shape[:2]
        pad = int(round(rough * 2.0))
        x0, y0 = max(0, int(seed_centre[0] - pad)), max(0, int(seed_centre[1] - pad))
        x1, y1 = min(w, int(seed_centre[0] + pad)), min(h, int(seed_centre[1] + pad))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None

        roi = gray[y0:y1, x0:x1]
        rcx, rcy = seed_centre[0] - x0, seed_centre[1] - y0

        mag, gx, gy = self._gradients(roi)
        edges = cv2.Canny(cv2.GaussianBlur(roi, (5, 5), 0), 40, 110)
        eys, exs = np.nonzero(edges)
        edge_pts = np.column_stack([exs, eys]).astype(np.float32)

        fit = None
        n_rim = 0
        cx_i, cy_i, r_i = rcx, rcy, float(rough)
        for _round in range(_FIT_ROUNDS):
            if _round == 0:
                lo, hi = r_i * _RAY_LO, r_i * _RAY_HI
            else:
                lo, hi = r_i * _REFINE_LO, r_i * _REFINE_HI
            ray_pts = self._rim_points_by_rays(mag, (cx_i, cy_i), lo, hi)
            if len(ray_pts) < 12:
                break
            ransac = self._ransac_ellipse(ray_pts, lo, hi)
            if ransac is None:
                break
            fit = ransac[1]
            n_rim = int(len(ray_pts))

            # tighten with the full edge set inside an elliptical band
            for _ in range(_OUTLIER_ITERS):
                if len(edge_pts) < 12:
                    break
                resid = np.abs(self._conic_residual(edge_pts, fit))
                align = self._rim_alignment(edge_pts, fit, gx, gy)
                band = edge_pts[(resid < _EDGE_BAND) & (align > _MIN_ALIGN)]
                if len(band) < 12:
                    band = edge_pts[resid < _EDGE_BAND]
                if len(band) < 12:
                    break
                n_rim = int(len(band))
                try:
                    fit = cv2.fitEllipse(band)
                    fit = cv2.fitEllipse(
                        self._trim_balanced(band, fit, _OUTLIER_KEEP))
                except cv2.error:
                    break

            a_, b_, _ = self.normalise_axes(fit[1][0], fit[1][1], fit[2])
            (cx_i, cy_i), r_i = fit[0], min(a_, float(max(h, w)))

        if fit is None:
            return None

        a, b, major_angle = self.normalise_axes(fit[1][0], fit[1][1], fit[2])

        if not (rough * _RAY_LO <= a <= rough * _RAY_HI):
            return None
        ratio = b / a
        if ratio < _MIN_RATIO or ratio > 1.0:
            return None

        if np.hypot(fit[0][0] - rcx, fit[0][1] - rcy) > _MAX_CENTRE_SHIFT * rough:
            return None

        (ecx, ecy), _, _ = fit
        return {
            "centre": (ecx + x0, ecy + y0),
            "a": a,
            "b": b,
            "angle": major_angle,
            "ratio": float(ratio),
            "tilt_deg": self.tilt_from_axes(a, b),
            "n_points": n_rim,
            "coverage": self._rim_coverage(fit, edge_pts),
        }

    def detect_coin_ellipse_auto(self, image, target_w=1200, param2=15):
        from src.coin_detector import CoinDetector

        h, w = image.shape[:2]
        scale = target_w / w if w > target_w else 1.0
        if scale < 1.0:
            small = cv2.resize(image, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)
        else:
            small = image

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        candidates = CoinDetector.hough_circle_candidates(gray, param2=param2)
        if len(candidates) == 0:
            return None

        best = None
        for cx, cy, r in candidates:
            ellipse = self.fit_coin_ellipse(gray, (cx, cy), r)
            if ellipse is None:
                continue
            # a genuine coin rim is traced all the way round; if the fit only
            # covers a fraction of its own outline it has latched onto texture
            if ellipse["n_points"] < _MIN_RIM_POINTS:
                continue
            if ellipse["coverage"] < _MIN_COVERAGE:
                continue

            if ellipse["a"] > _MAX_A_OVER_SEED * r:
                continue

            # Score
            r_seed = max(float(r), 1.0)
            deviation = abs(ellipse["a"] - r_seed) / r_seed
            dev_score = 1.0 / (1.0 + deviation)
            count_score = min(1.0, ellipse["n_points"] / _MIN_RIM_POINTS)

            # score = (ellipse["coverage"], ellipse["n_points"])
            score = (0.50 * ellipse["coverage"]
                    + 0.30 * dev_score
                    + 0.20 * count_score)
            if best is None or score > best[0]:
                best = (score, ellipse)

        if best is None:
            return None

        ellipse = best[1]
        ellipse["score"] = float(best[0])
        # map the low-res fit back to full-resolution pixels (angles unchanged)
        inv = 1.0 / scale
        cx, cy = ellipse["centre"]

        # if os.environ.get("COIN_DEBUG"):
        #     print(f"  cand r={r:.1f} a={ellipse['a']:.1f} "
        #             f"cov={ellipse['coverage']:.2f} n={ellipse['n_points']} "
        #             f"dev={deviation:.2f} -> score={score:.3f}")
        
        return {
            **ellipse,
            "centre": (cx * inv, cy * inv),
            "a": ellipse["a"] * inv,
            "b": ellipse["b"] * inv,
            "detection_scale": scale,
            "candidates": int(len(candidates)),
        }

    def detect_coin_ellipse_manual(self, image_path, target_w=1000):
        img = imread(image_path)
        if img is None:
            print(f"Cannot read image: {image_path}")
            return None

        h, w = img.shape[:2]
        scale = target_w / w if w > target_w else 1.0
        display = cv2.resize(img, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)

        points = []
        window = "Click coin CENTRE then 3 EDGE points (ESC to cancel)"

        def on_click(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
                points.append((x, y))
                colour = (0, 0, 255) if len(points) == 1 else (0, 255, 0)
                cv2.circle(display, (x, y), 6, colour, -1)
                cv2.imshow(window, display)

        cv2.imshow(window, display)
        cv2.setMouseCallback(window, on_click)
        print("Click the CENTRE of the coin, then 3 well-spread points on its edge.")

        while len(points) < 4:
            key = cv2.waitKey(50) & 0xFF
            if key == 27:                      # ESC
                cv2.destroyAllWindows()
                return None
        cv2.destroyAllWindows()

        centre = (points[0][0] / scale, points[0][1] / scale)
        edge = [(px / scale, py / scale) for px, py in points[1:]]

        solved = self.ellipse_from_centre_and_points(centre, edge)
        if solved is None:
            print("Could not fit an ellipse to those points.")
            return None

        a, b, angle = solved
        return {
            "centre": centre, "a": a, "b": b, "angle": angle,
            "ratio": b / a, "tilt_deg": self.tilt_from_axes(a, b),
            "n_points": 3, "detection_scale": 1.0,
        }

    # rectification
    def rectify(self, image, matrix, output_scale=1.0):
        """Warp `image` by `matrix`, optionally rescaling the result."""
        h, w = image.shape[:2]
        M = matrix.copy()
        if output_scale != 1.0:
            M = np.diag([output_scale, output_scale, 1.0]) @ M

        # transformed size: warp the four corners, take the bounding box
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
        corners = cv2.perspectiveTransform(corners[None, :, :], M)[0]
        out_w = max(1, int(round(corners[:, 0].max())))
        out_h = max(1, int(round(corners[:, 1].max())))

        warped = cv2.warpPerspective(image, M, (out_w, out_h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(0, 0, 0))
        return warped, M

    def rectify_with_coin(self, image_path, manual=False, output_scale=1.0,
                          max_width=None, coin=None):
        image = imread(image_path)
        if image is None:
            return {"ok": False, "reason": f"cannot read {image_path}"}

        if coin is None:
            if manual:
                coin = self.detect_coin_ellipse_manual(image_path)
                if coin is None:
                    return {"ok": False, "reason": "manual selection cancelled"}
            else:
                coin = self.detect_coin_ellipse_auto(image)
                if coin is None:
                    return {"ok": False, "reason": "coin ellipse not found"}
        return self.rectify_with_coin_array(image, coin, output_scale, max_width)

    def rectify_with_coin_array(self, image, coin=None, output_scale=1.0,
                                max_width=None):
        if image is None:
            return {"ok": False, "reason": "no image supplied"}
        if coin is None:
            coin = self.detect_coin_ellipse_auto(image)
        if coin is None:
            return {"ok": False, "reason": "coin ellipse not found"}

        cx, cy = coin["centre"]
        a, b = coin["a"], coin["b"]
        angle = coin["angle"]

        if max_width is not None:
            # estimate the post-warp width and shrink if it would blow up
            est_w = image.shape[1] * output_scale * max(1.0, a / b)
            if est_w > max_width:
                output_scale *= max_width / est_w

        matrix = self.rectify_matrix(cx, cy, a, b, angle)
        warped, matrix_eff = self.rectify(image, matrix, output_scale)

        scale_true = (2.0 * a) / self.coin_diameter_cm
        scale_before = (2.0 * np.sqrt(a * b)) / self.coin_diameter_cm
        pixels_per_cm = scale_true * output_scale

        return {
            "ok": True,
            "rectified": warped,
            "matrix": matrix_eff,
            "pixels_per_cm": float(pixels_per_cm),
            "scale_true": float(scale_true),
            "scale_before": float(scale_before),
            "correction": float(scale_true / scale_before),
            "output_scale": float(output_scale),
            "tilt_deg": float(coin["tilt_deg"]),
            "ellipse": coin,
            "image_size": (image.shape[1], image.shape[0]),
        }

    @staticmethod
    def transform_points(matrix, points):
        # Apply a 3x3 homography to an (N, 2) array of points
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, matrix).reshape(-1, 2)

    def annotate(self, image, coin, colour=(0, 0, 255)):
        """Draw the fitted ellipse and centre on a copy of `image`."""
        vis = image.copy()
        poly = self.ellipse_polygon(coin["centre"], coin["a"], coin["b"],
                                    coin["angle"], n=240)
        cv2.polylines(vis, [poly], True, colour, 3)
        cv2.circle(vis, (int(coin["centre"][0]), int(coin["centre"][1])), 6,
                   (255, 0, 0), -1)
        cv2.putText(vis, f"tilt {coin['tilt_deg']:.1f} deg", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        return vis


def main(argv):
    # Demo / CLI: rectify one or more images and report the scale correction.
    from pathlib import Path

    if not argv:
        argv = ["data/raw/orange.jpg"]

    manual = "--manual" in argv
    paths = [p for p in argv if not p.startswith("--")]

    rect = PerspectiveRectifier()
    for path in paths:
        print("=" * 60)
        print(path)
        out = rect.rectify_with_coin(path, manual=manual, max_width=2400)
        if not out["ok"]:
            print(f"  FAILED: {out['reason']}")
            continue

        e = out["ellipse"]
        print(f"  coin ellipse : a={e['a']:.1f} b={e['b']:.1f} "
              f"ratio={e['ratio']:.3f} ({e['n_points']} pts kept)")
        print(f"  tilt         : {out['tilt_deg']:.2f} deg")
        print(f"  scale before : {out['scale_before']:.2f} px/cm  (naive, circular)")
        print(f"  scale true   : {out['scale_true']:.2f} px/cm  (tilt corrected)")
        print(f"  correction   : {out['correction']:.4f}x")
        print(f"  output scale : {out['output_scale']:.3f}x  "
              f"-> {out['rectified'].shape[1]}x{out['rectified'].shape[0]}")

        img = imread(path)
        annotated = rect.annotate(img, e)
        stem = Path(path).stem
        imwrite(f"output/{stem}_coin_ellipse.jpg", annotated)
        imwrite(f"output/{stem}_rectified.jpg", out["rectified"])
        print(f"  wrote output/{stem}_coin_ellipse.jpg, "
              f"output/{stem}_rectified.jpg")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
