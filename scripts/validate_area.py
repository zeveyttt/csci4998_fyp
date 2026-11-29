"""
Area stability across camera angles -- the Week 2 evidence table.

    python scripts/validate_area.py [reference_image] [--orientation DEG]

Why this is the table that matters
----------------------------------
`validate_scale.py` shows the px/cm estimate stops drifting.  That is necessary
but not sufficient, because px/cm never reaches the calorie number on its own --
it reaches it through an AREA.  Calories are proportional to area, so a scale
that is perfectly stable still produces drifting calories if the area is
measured on a foreshortened frame.

And it is: a tilted camera squashes the food by cos(tilt) along the same axis
that squashes the coin's minor axis.  Dividing a squashed pixel area by a
corrected px/cm under-reports every area by exactly that factor -- 10% at 25 deg,
41% at 45 deg.

So this script measures the thing that is actually multiplied into the answer:

    naive       the pipeline run on the raw frame, with the tilt-corrected scale
                but no warp -- i.e. what wiring the scale alone would give you
    rectified   the pipeline run on the frame after `pipeline.py` un-tilts it

The reference is the area measured on the already-top-down frame, which by
construction has no tilt and is therefore the ground truth.

Usage notes
-----------
Each angle costs one YOLO pass, so a full sweep takes a minute or two.

Writes output/area_vs_angle.png and output/area_check/.
"""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import OUTPUT_DIR
from src.image_io import imread, imwrite
from src.perspective import PerspectiveRectifier
from src.pipeline import SingleImagePipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_scale import ANGLES_ABOVE_TABLE, synth_tilt


def measure(pipeline, path, pixels_per_cm, ellipse=None):
    """Total food area in cm^2 from one pipeline run."""
    out = pipeline.run(path, pixels_per_cm=pixels_per_cm,
                       coin_ellipse=ellipse, save_prefix="_area_tmp")
    return (sum(item["area_cm2"] for item in out["items"]),
            [item["name"] for item in out["items"]])


def main(argv):
    orientation = 30.0
    if "--orientation" in argv:
        orientation = float(argv[argv.index("--orientation") + 1])
    paths = [a for a in argv if not a.startswith("--") and a != str(orientation)]
    ref_path = paths[0] if paths else "data/raw/orange.jpg"

    rect = PerspectiveRectifier()
    ref = imread(ref_path)
    if ref is None:
        print(f"Cannot read reference image: {ref_path}")
        return 1

    # Start from the top-down frame so the synthesised tilt is the only tilt.
    base = rect.rectify_with_coin(ref_path, output_scale=1.0)
    if not base["ok"]:
        print(f"Reference rectification failed: {base['reason']}")
        return 1
    topdown = base["rectified"]
    true_scale = base["pixels_per_cm"]

    out_dir = OUTPUT_DIR / "area_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = SingleImagePipeline(volume_method="area_height")

    # ground truth: the un-tilted frame itself
    truth_path = out_dir / "elev90_topdown.jpg"
    imwrite(str(truth_path), topdown)
    true_area, names = measure(pipeline, str(truth_path), true_scale)
    print(f"reference      : {ref_path}")
    print(f"top-down frame : {topdown.shape[1]}x{topdown.shape[0]}")
    print(f"true scale     : {true_scale:.2f} px/cm")
    print(f"ground-truth area: {true_area:.1f} cm^2   (food: {', '.join(names)})")
    print()
    print(f"  {'camera':>7} {'tilt':>6} {'naive':>9} {'err':>9} "
          f"{'rectified':>10} {'err':>9}")
    print(f"  {'-'*7} {'-'*6} {'-'*9} {'-'*9} {'-'*10} {'-'*9}")

    rows = []
    failed = []
    for elevation in ANGLES_ABOVE_TABLE:
        tilt = 90.0 - elevation
        synth = topdown if tilt == 0.0 else synth_tilt(topdown, tilt, orientation)
        synth_path = out_dir / f"elev{elevation:02d}_tilted.jpg"
        imwrite(str(synth_path), synth)

        ellipse = rect.detect_coin_ellipse_auto(synth)
        if ellipse is None:
            failed.append(elevation)
            print(f"  {elevation:>6}deg {tilt:>5.1f}  NOT DETECTED -- "
                  f"coin rim too foreshortened to fit")
            continue

        scale = 2.0 * ellipse["a"] / rect.coin_diameter_cm

        naive_area, _ = measure(pipeline, str(synth_path), scale, ellipse=None)
        rect_area, _ = measure(pipeline, str(synth_path), scale, ellipse=ellipse)

        naive_err = (naive_area - true_area) / true_area * 100.0
        rect_err = (rect_area - true_area) / true_area * 100.0
        rows.append((elevation, tilt, naive_area, naive_err, rect_area, rect_err))

        print(f"  {elevation:>6}deg {tilt:>5.1f} {naive_area:>9.1f} "
              f"{naive_err:>+8.1f}% {rect_area:>10.1f} {rect_err:>+8.1f}%")

    if not rows:
        print("\nNo angles succeeded -- nothing to summarise.")
        return 1

    naive_spread = max(r[3] for r in rows) - min(r[3] for r in rows)
    rect_spread = max(r[5] for r in rows) - min(r[5] for r in rows)

    print()
    print(f"  naive area error spread across angles    : {naive_spread:6.2f}%")
    print(f"  rectified area error spread, all angles  : {rect_spread:6.2f}%"
          f"   ({len(rows)} of {len(ANGLES_ABOVE_TABLE)} angles fitted)")
    if failed:
        print(f"  angles not fitted                        : "
              + ", ".join(f"{e:.0f}deg" for e in failed))
    print()
    print("  The naive column is the trap: its SCALE is already tilt-corrected,")
    print("  so it looks like the tilt has been handled -- but the area it")
    print("  multiplies by is still squashed, so the error grows with angle.")
    print("  Rectifying the frame is what removes it.")

    ok = rect_spread < 3.0
    print()
    print(f"  [{'PASS' if ok else 'CHECK'}] rectified area error spread "
          f"{rect_spread:.2f}% against the 3% target")

    _plot(rows, str(OUTPUT_DIR / "area_vs_angle.png"))
    return 0


def _plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ev = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axhline(0, color="grey", lw=1, ls="--")
    ax.axhspan(-3, 3, color="green", alpha=0.08, label="+/-3% target band")
    ax.plot(ev, [r[3] for r in rows], "o-", color="#c0392b",
            label="naive (corrected scale, raw frame)")
    ax.plot(ev, [r[5] for r in rows], "s-", color="#27ae60",
            label="rectified (frame un-tilted)")
    ax.set_xlabel("camera elevation above the table (degrees)")
    ax.set_ylabel("measured food area error vs ground truth (%)")
    ax.set_title("Measured food area error vs camera angle")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"  wrote {path}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
