"""
Tests for src.perspective.

Run directly:   python tests/test_perspective.py
"""

import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.image_io import imread
from src.perspective import PerspectiveRectifier

# Use a disc with a known diameter so pixels_per_cm is exact in the tests.
TEST_COIN_DIAMETER_CM = 2.55
DISC_RADIUS_PX = 120
FRAME = (900, 1200)          # h, w
CENTRE = (600.0, 450.0)


def main():
    """Run main() of the test module, returning 0 on success."""
    failures = []

    def check(name, ok, detail=""):
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}{('  ' + detail) if detail else ''}")
        if not ok:
            failures.append(name)

    # 1. Analytic round-trip
    print("\n1. Analytic round-trip (synthetic disc, known tilt)")

    rect = PerspectiveRectifier(coin_diameter_cm=TEST_COIN_DIAMETER_CM)
    base = np.zeros((FRAME[0], FRAME[1], 3), dtype=np.uint8)
    cv2.circle(base, (int(CENTRE[0]), int(CENTRE[1])), DISC_RADIUS_PX,
               (255, 255, 255), -1)
    true_area = np.pi * DISC_RADIUS_PX ** 2

    def blob_ellipse(img):
        """Largest bright blob -> (a, b, angle, area)."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        _, (w_ax, h_ax), ang_raw = cv2.fitEllipse(c)
        a, b, ang = rect.normalise_axes(w_ax, h_ax, ang_raw)
        return a, b, ang, cv2.contourArea(c)

    for tilt_deg in (15, 30, 45, 60):
        for orient_deg in (0, 35, 90, 140):
            s = np.cos(np.radians(tilt_deg))
            phi = np.radians(orient_deg)
            rot = np.array([[np.cos(phi), -np.sin(phi)],
                            [np.sin(phi), np.cos(phi)]])
            linear = rot @ np.diag([1.0, s]) @ rot.T
            M_synth = np.eye(3)
            M_synth[:2, :2] = linear
            c = np.array(CENTRE)
            M_synth[:2, 2] = c - linear @ c

            tilted = cv2.warpPerspective(base, M_synth, (FRAME[1], FRAME[0]))

            # the analytic answer: major axis unchanged, minor axis x cos(theta)
            a_expect = DISC_RADIUS_PX
            b_expect = DISC_RADIUS_PX * s

            # rectify using the *analytic* ellipse (tests the matrix maths only)
            M_rect = rect.rectify_matrix(CENTRE[0], CENTRE[1],
                                         a_expect, b_expect, orient_deg)
            fixed = cv2.warpPerspective(tilted, M_rect, (FRAME[1], FRAME[0]))

            a0, b0, _, area0 = blob_ellipse(tilted)
            a1, b1, _, area1 = blob_ellipse(fixed)

            # tolerance: a 60 deg tilt compresses area to 50%, so any error
            # would be glaring; 3% is a generous pass bar for bilinear resampling
            area_err = abs(area1 - true_area) / true_area
            shape_err = abs(a1 - b1) / a_expect
            naive_err = abs(area0 - true_area) / true_area

            check(
                f"tilt={tilt_deg:>2} orient={orient_deg:>3}",
                area_err < 0.03 and shape_err < 0.03,
                f"area err {naive_err*100:5.1f}% -> {area_err*100:4.1f}%   "
                f"a/b after {a1:6.1f}/{b1:6.1f} (want {a_expect:.0f})",
            )

    # 2. Tilt recovery from the ellipse geometry
    print("\n2. tilt_from_axes / normalise_axes")
    check("tilt_from_axes(100, 100) == 0",
          abs(rect.tilt_from_axes(100, 100)) < 1e-6)
    check("tilt_from_axes(100, 70.71) ~= 45 deg",
          abs(rect.tilt_from_axes(100, 100 * np.cos(np.radians(45))) - 45) < 0.1)
    # full axes (80, 200) -> semi-axes (100, 40); major axis is the 200 one and
    # it sits at angle + 90 because fitEllipse put it in the "height" slot
    a, b, ang = rect.normalise_axes(80.0, 200.0, 10.0)
    check("normalise_axes returns semi-axes with a >= b on the major axis",
          abs(a - 100.0) < 1e-9 and abs(b - 40.0) < 1e-9 and abs(ang - 100.0) < 1e-9,
          f"a={a} b={b} angle={ang} (want 100/40/100)")

    # 3. Manual 3-point ellipse solve
    print("\n3. ellipse_from_centre_and_points")

    def float_ellipse_points(centre, a, b, ang, n=360):
        """Exact (float) points on an ellipse -- the int32 polygon used for
        drawing carries ~0.5px quantization, which would dominate this test."""
        phi = np.radians(ang)
        t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        ex, ey = a * np.cos(t), b * np.sin(t)
        return np.column_stack([
            centre[0] + ex * np.cos(phi) - ey * np.sin(phi),
            centre[1] + ex * np.sin(phi) + ey * np.cos(phi),
        ])

    for a_t, b_t, ang_t in [(120.0, 90.0, 20.0), (150.0, 60.0, 75.0)]:
        pts = float_ellipse_points(CENTRE, a_t, b_t, ang_t)
        # three well-spread boundary points (indices 0, 120, 240 -> 0/120/240 deg)
        three = pts[[0, 120, 240]]
        solved = rect.ellipse_from_centre_and_points(CENTRE, three)
        if solved is None:
            check(f"3 boundary points -> a={a_t} b={b_t} ang={ang_t}", False,
                  "returned None")
            continue
        a_s, b_s, ang_s = solved
        d_ang = abs(ang_s - ang_t) if abs(ang_s - ang_t) <= 90 else 180 - abs(ang_s - ang_t)
        ok = abs(a_s - a_t) < 0.05 and abs(b_s - b_t) < 0.05 and d_ang < 0.05
        check(f"3 boundary points -> a={a_t} b={b_t} ang={ang_t}", ok,
              f"solved a={a_s:.2f} b={b_s:.2f} ang={ang_s:.2f}")

    # a realistic case: clicks land a couple of pixels off -> ~1% is acceptable
    pts = float_ellipse_points(CENTRE, 120.0, 90.0, 20.0)[[0, 120, 240]]
    noisy = pts + np.array([[2.0, -1.0], [-1.5, 2.0], [0.5, 1.5]])
    solved = rect.ellipse_from_centre_and_points(CENTRE, noisy)
    ok = solved is not None and abs(solved[0] - 120.0) / 120.0 < 0.03
    check("3 boundary points with +-2px click error stay within 3%",
          ok, "returned None" if solved is None else
          f"solved a={solved[0]:.1f} b={solved[1]:.1f} ang={solved[2]:.1f}")

    # 4. Real image: coin ellipse detection is sane
    print("\n4. Real image (data/raw/orange.jpg)")
    sample = os.path.join(PROJECT_ROOT, "data", "raw", "orange.jpg")
    if not os.path.exists(sample):
        print("  [SKIP] sample image not present")
    else:
        img = imread(sample)
        ell = rect.detect_coin_ellipse_auto(img)
        if ell is None:
            check("coin ellipse detected", False, "detector returned None")
        else:
            o = ell["centre"]
            in_frame = 0 <= o[0] <= img.shape[1] and 0 <= o[1] <= img.shape[0]
            check("coin ellipse detected", True,
                  f"a={ell['a']:.1f} b={ell['b']:.1f} "
                  f"tilt={ell['tilt_deg']:.1f} deg n={ell['n_points']}")
            check("ellipse centre lies inside the image", in_frame,
                  f"centre={tuple(round(v, 1) for v in o)}")
            check("tilt is in a plausible range", 0.0 <= ell["tilt_deg"] < 70.0,
                  f"{ell['tilt_deg']:.1f} deg")

    print("\n" + "=" * 60)
    if failures:
        print(f"{len(failures)} FAILED: {', '.join(failures)}")
        return 1
    print("All perspective tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
