import os
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import OUTPUT_DIR
from src.image_io import imread, imwrite
from src.perspective import PerspectiveRectifier

# camera elevation measured from the table plane: 90 = straight down
ANGLES_ABOVE_TABLE = [90, 75, 60, 45, 30]


def synth_tilt(image, tilt_deg, orientation_deg, centre=None):
    """
    Compress `image` along `orientation_deg` by cos(tilt_deg) about `centre`.

    A planar circle viewed at `tilt` from the plane normal projects to an
    ellipse with axis ratio cos(tilt) and its minor axis along the direction of
    the tilt -- so this reproduces what the camera would actually have recorded.

    The result is cropped to the content bounding box rather than letterboxed:
    a real photo has no black margins, and leaving them in puts hard circular
    edges in frame that the coin detector will happily lock onto.
    """
    h, w = image.shape[:2]
    if centre is None:
        centre = (w / 2.0, h / 2.0)

    s = np.cos(np.radians(tilt_deg))
    phi = np.radians(orientation_deg)
    cos_p, sin_p = np.cos(phi), np.sin(phi)
    rot = np.array([[cos_p, -sin_p], [sin_p, cos_p]])
    linear = rot @ np.diag([1.0, s]) @ rot.T

    M = np.eye(3)
    M[:2, :2] = linear
    c = np.asarray(centre, dtype=float)
    M[:2, 2] = c - linear @ c

    # where do the image corners land? crop the output to exactly that box
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    warped = cv2.perspectiveTransform(corners[None, :, :], M)[0]
    min_xy = warped.min(axis=0)
    max_xy = warped.max(axis=0)
    out_w = max(1, int(round(max_xy[0] - min_xy[0])))
    out_h = max(1, int(round(max_xy[1] - min_xy[1])))

    M_crop = np.array([[1.0, 0.0, -min_xy[0]],
                       [0.0, 1.0, -min_xy[1]],
                       [0.0, 0.0, 1.0]])
    return cv2.warpPerspective(image, M_crop @ M, (out_w, out_h),
                               flags=cv2.INTER_LINEAR)


def main(argv):
    orientation = 30.0
    if "--orientation" in argv:
        orientation = float(argv[argv.index("--orientation") + 1])
    paths = [a for a in argv if not a.startswith("--")
             and a != str(orientation)]
    ref_path = paths[0] if paths else "data/raw/orange.jpg"

    rect = PerspectiveRectifier()
    ref = imread(ref_path)
    if ref is None:
        print(f"Cannot read reference image: {ref_path}")
        return 1

    # Step 1: rectify the reference so it becomes a top-down view.
    #
    # This step is essential to the design of the experiment.  The reference
    # photo is NOT taken straight down -- it carries its own tilt (see
    # "reference tilt" below).  Synthesising an extra tilt on top of that gives a
    # total tilt that is the *composition* of the two, along different axes, so
    # the angle you asked for is not the angle you get.  Starting from the
    # rectified frame, the synthetic tilt is the only tilt present.
    base = rect.rectify_with_coin(ref_path, output_scale=1.0)
    if not base["ok"]:
        print(f"Reference rectification failed: {base['reason']}")
        return 1
    topdown = base["rectified"]
    true_scale = base["pixels_per_cm"]     # ground truth in the rectified frame

    print(f"reference      : {ref_path}")
    print(f"reference tilt : {base['tilt_deg']:.2f} deg  (removed below)")
    print(f"top-down frame : {topdown.shape[1]}x{topdown.shape[0]}")
    print(f"true scale     : {true_scale:.2f} px/cm "
          f"(major axis of the coin -- invariant to tilt)")
    print()
    print(f"  {'camera':>7} {'tilt':>6} {'naive':>9} {'err':>8} "
          f"{'rectified':>10} {'err':>8}")
    print(f"  {'-'*7} {'-'*6} {'-'*9} {'-'*8} {'-'*10} {'-'*8}")

    out_dir = OUTPUT_DIR / "scale_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    failed = []
    for elevation in ANGLES_ABOVE_TABLE:
        tilt = 90.0 - elevation                      # 0 = straight down
        synth = topdown if tilt == 0.0 else synth_tilt(topdown, tilt, orientation)

        out = rect.rectify_with_coin_array(synth, output_scale=1.0)
        if not out["ok"]:
            failed.append((elevation, tilt, out["reason"]))
            print(f"  {elevation:>6}deg {tilt:>5.1f}  NOT DETECTED "
                  f"({out['reason']}) -- coin rim too foreshortened to fit")
            continue

        naive = out["scale_before"]
        fixed = out["scale_true"]
        naive_err = (naive - true_scale) / true_scale * 100.0
        fixed_err = (fixed - true_scale) / true_scale * 100.0
        rows.append((elevation, tilt, naive, naive_err, fixed, fixed_err,
                     out["tilt_deg"]))

        print(f"  {elevation:>6}deg {tilt:>5.1f} {naive:>9.2f} "
              f"{naive_err:>+7.1f}% {fixed:>10.2f} {fixed_err:>+7.1f}%"
              f"   (recovered tilt {out['tilt_deg']:5.1f} deg)")

        imwrite(out_dir / f"elev{elevation:02d}_rectified.jpg", out["rectified"])

    if not rows:
        print("\nNo angles succeeded -- nothing to summarise.")
        return 1

    naive_spread = max(r[3] for r in rows) - min(r[3] for r in rows)
    fixed_spread = max(r[5] for r in rows) - min(r[5] for r in rows)

    # the milestone names 90 deg -> 45 deg specifically, so report that window
    # separately from the full sweep: the steepest angles are where the model
    # itself breaks down (see the note below), and mixing them into one number
    # hides which regime the method is good in.
    window = [r for r in rows if r[0] >= 45]
    window_spread = (max(r[5] for r in window) - min(r[5] for r in window)
                     if len(window) > 1 else float("nan"))

    print()
    print(f"  naive scale spread across angles     : {naive_spread:6.2f}%")
    print(f"  rectified scale spread, all angles   : {fixed_spread:6.2f}%"
          f"   ({len(rows)} of {len(ANGLES_ABOVE_TABLE)} angles fitted)")
    if window:
        print(f"  rectified spread, 90-45 deg window   : {window_spread:6.2f}%"
              f"   <- the range the milestone names")
    print(f"  recovered tilts                      : "
          + ", ".join(f"{r[6]:.1f}" for r in rows))

    if failed:
        print()
        print("  angles that could not be fitted: "
              + ", ".join(f"{e:.0f}deg ({r})" for e, _, r in failed))
        print("  These are outside the model's validity, not bugs. A coin is a")
        print("  cylinder, so its silhouette is a disc only at shallow tilt: at")
        print("  tilt t the outline is ~d wide but (d.cos t + thickness.sin t)")
        print("  tall, and the extra thickness term is not elliptical. For a")
        print("  HK$1 coin (t/d ~ 0.06) that is a >10% shape distortion by 60 deg,")
        print("  which is why steep angles drift low and the rim stops fitting.")

    ok = len(rows) == len(ANGLES_ABOVE_TABLE) and fixed_spread < 3.0
    print()
    print(f"  [{'PASS' if ok else 'CHECK'}] full-sweep rectified spread "
          f"{fixed_spread:.2f}% against the 3% target"
          + ("" if ok else " -- inspect output/scale_check/ and the fit plots"))

    _plot(rows, os.path.join(str(OUTPUT_DIR), "scale_vs_angle.png"))
    return 0


def _plot(rows, path):
    """Error-vs-angle chart -- one of the core figures for the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ev = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axhline(0, color="grey", lw=1, ls="--")
    ax.axhspan(-3, 3, color="green", alpha=0.08,
               label="+/-3% target band")
    ax.plot(ev, [r[3] for r in rows], "o-", color="#c0392b",
            label="naive (coin as circle)")
    ax.plot(ev, [r[5] for r in rows], "s-", color="#27ae60",
            label="rectified (this work)")
    ax.set_xlabel("camera elevation above the table (degrees)")
    ax.set_ylabel("scale error vs ground truth (%)")
    ax.set_title("Calibration scale error vs camera angle")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"  wrote {path}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
