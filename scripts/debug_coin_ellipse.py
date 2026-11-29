"""
Debug the automatic coin-ellipse detection.

When auto-detection fails -- the scale comes out 3x too large, or the tilt is
wrong -- there is no way to tell from the printed numbers which stage went
wrong:

    * Hough found no candidate at all (the coin rim is too faint)
    * Hough found the coin AND a speckle, and the scoring picked the speckle
    * The scoring picked the coin but the ellipse fit latched onto an arc
"""

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import OUTPUT_DIR, COIN_DIAMETER_CM
from src.image_io import imread, imwrite
from src.perspective import PerspectiveRectifier, _MIN_RIM_POINTS, _MIN_COVERAGE
from src.coin_detector import CoinDetector
from src.perspective import (PerspectiveRectifier,
                             _MIN_RIM_POINTS, _MIN_COVERAGE,
                             _MAX_A_OVER_SEED)


def main(argv):
    if not argv:
        print(__doc__)
        return 1

    target_w = 1200
    if "--target-w" in argv:
        target_w = int(argv[argv.index("--target-w") + 1])
    paths = [a for a in argv if not a.startswith("--") and a != str(target_w)]
    if not paths:
        print("No image path given.")
        return 1
    image_path = paths[0]

    img = imread(image_path)
    if img is None:
        print(f"Cannot read {image_path}")
        return 1

    h, w = img.shape[:2]
    print(f"image: {image_path}  ({w}x{h})")

    out_dir = OUTPUT_DIR / "debug_coin"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_path).stem

    rect = PerspectiveRectifier(COIN_DIAMETER_CM)

    # Downscale exactly as detect_coin_ellipse_auto does
    scale = target_w / w if w > target_w else 1.0
    if scale < 1.0:
        small = cv2.resize(img, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
    else:
        small = img
    sh, sw = small.shape[:2]
    print(f"working resolution: {sw}x{sh}  (scale={scale:.3f})")

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Hough candidates
    candidates = CoinDetector.hough_circle_candidates(gray, param2=15)
    print(f"Hough candidates: {len(candidates)}")

    cand_vis = small.copy()
    for i, (cx, cy, r) in enumerate(candidates):
        cv2.circle(cand_vis, (int(round(cx)), int(round(cy))),
                   int(round(r)), (0, 255, 255), 2)
        cv2.putText(cand_vis, f"#{i}", (int(cx) + 5, int(cy) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    imwrite(str(out_dir / f"{stem}_candidates.jpg"), cand_vis)

    # Fit ellipse to each candidate
    fits_vis = small.copy()
    report_lines = []
    report_lines.append(f"image: {image_path}")
    report_lines.append(f"working resolution: {sw}x{sh} (scale={scale:.3f})")
    report_lines.append(f"Hough candidates: {len(candidates)}")
    report_lines.append("")
    report_lines.append(
        f"{'idx':>3} {'cx':>7} {'cy':>7} {'r':>7} "
        f"{'a':>7} {'b':>7} {'ratio':>6} {'tilt':>7} "
        f"{'npts':>5} {'cover':>6} {'pass':>5}")
    report_lines.append("-" * 80)

    best_score = None
    best_idx = None

    for i, (cx, cy, r) in enumerate(candidates):
        ellipse = rect.fit_coin_ellipse(gray, (cx, cy), r)
        if ellipse is None:
            report_lines.append(
                f"{i:>3} {cx:>7.1f} {cy:>7.1f} {r:>7.1f}   -- fit failed --")
            continue

        a = ellipse["a"]
        b = ellipse["b"]
        ratio = ellipse["ratio"]
        tilt = ellipse["tilt_deg"]
        npts = ellipse["n_points"]
        cover = ellipse["coverage"]

        # Same gates detect_coin_ellipse_auto applies
        npts_ok = npts >= _MIN_RIM_POINTS
        cover_ok = cover >= _MIN_COVERAGE
        size_ok = a <= _MAX_A_OVER_SEED * r
        passes = npts_ok and cover_ok and size_ok

        report_lines.append(
            f"{i:>3} {cx:>7.1f} {cy:>7.1f} {r:>7.1f} "
            f"{a:>7.1f} {b:>7.1f} {ratio:>6.3f} {tilt:>7.1f} "
            f"{npts:>5} {cover:>6.3f} {str(passes):>5}")

        # Colour: green = passed gates, red = rejected
        colour = (0, 255, 0) if passes else (0, 0, 255)
        poly = rect.ellipse_polygon(ellipse["centre"], a, b, ellipse["angle"])
        cv2.polylines(fits_vis, [poly], True, colour, 2)
        cv2.putText(fits_vis, f"#{i}",
                    (int(ellipse["centre"][0]) + 5, int(ellipse["centre"][1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)

        # Score exactly as detect_coin_ellipse_auto does
        if passes:
            r_seed = max(float(r), 1.0)
            deviation = abs(a - r_seed) / r_seed
            dev_score = 1.0 / (1.0 + deviation)
            count_score = min(1.0, npts / _MIN_RIM_POINTS)
            score = 0.50 * cover + 0.30 * dev_score + 0.20 * count_score
            if best_score is None or score > best_score:
                best_score = score
                best_idx = i
                best_ellipse = ellipse

    imwrite(str(out_dir / f"{stem}_fits.jpg"), fits_vis)

    # Winner
    winner_vis = small.copy()
    if best_idx is not None:
        e = best_ellipse
        cx, cy = e["centre"]
        a, b = e["a"], e["b"]
        theta = np.radians(e["angle"])
        poly = rect.ellipse_polygon(e["centre"], a, b, e["angle"])
        cv2.polylines(winner_vis, [poly], True, (0, 255, 0), 3)

        # Major axis (a) and minor axis (b), drawn through the coin centre
        dx, dy = np.cos(theta), np.sin(theta)
        cv2.line(winner_vis, (int(cx - a * dx), int(cy - a * dy)),
                 (int(cx + a * dx), int(cy + a * dy)), (0, 0, 255), 2)
        cv2.putText(winner_vis, "a",
                    (int(cx + a * dx * 0.65), int(cy + a * dy * 0.65) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        nx, ny = -np.sin(theta), np.cos(theta)
        cv2.line(winner_vis, (int(cx - b * nx), int(cy - b * ny)),
                 (int(cx + b * nx), int(cy + b * ny)), (255, 0, 0), 2)
        cv2.putText(winner_vis, "b",
                    (int(cx + b * nx * 0.65), int(cy + b * ny * 0.65) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Tilt label placed next to the coin, not in the image corner
        label = f"tilt {e['tilt_deg']:.1f} deg"
        lx = int(np.clip(cx - 90, 5, sw - 240))
        ly = int(np.clip(cy - a - 25, 30, sh - 10))
        cv2.putText(winner_vis, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        report_lines.append("")
        report_lines.append(f"winner: candidate #{best_idx}")
        report_lines.append(f"  centre = ({e['centre'][0]:.1f}, {e['centre'][1]:.1f})")
        report_lines.append(f"  a = {e['a']:.1f} px, b = {e['b']:.1f} px")
        report_lines.append(f"  ratio = {e['ratio']:.3f}, tilt = {e['tilt_deg']:.2f} deg")
        report_lines.append(f"  n_points = {e['n_points']}, coverage = {e['coverage']:.3f}")
        report_lines.append(f"  score = {best_score:.4f}")
        scale_true = 2.0 * e["a"] / COIN_DIAMETER_CM / scale
        report_lines.append(
            f"  scale (in source pixels) = {scale_true:.2f} px/cm")
    else:
        cv2.putText(winner_vis, "NO WINNER", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        report_lines.append("")
        report_lines.append("winner: NONE -- every candidate was rejected")

    imwrite(str(out_dir / f"{stem}_winner.jpg"), winner_vis)

    report_path = out_dir / f"{stem}_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print()
    for line in report_lines:
        print(line)
    print()
    print(f"wrote {out_dir}/{stem}_candidates.jpg")
    print(f"wrote {out_dir}/{stem}_fits.jpg")
    print(f"wrote {out_dir}/{stem}_winner.jpg")
    print(f"wrote {report_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
