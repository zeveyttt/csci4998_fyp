import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import COIN_DIAMETER_CM
from src.coin_detector import CoinDetector
from src.image_io import imread
from src.perspective import PerspectiveRectifier

N_ORIENTATIONS = 12          # click rotations to sample
CLICK_JITTER_PX = 2.0        # a careful click is worth about +-2 px
RNG_SEED = 0


def rim_point(ellipse, t):
    """A point on the fitted ellipse at parametric angle `t` (radians)."""
    phi = np.radians(ellipse["angle"])
    ex, ey = ellipse["a"] * np.cos(t), ellipse["b"] * np.sin(t)
    cx, cy = ellipse["centre"]
    return np.array([cx + ex * np.cos(phi) - ey * np.sin(phi),
                     cy + ex * np.sin(phi) + ey * np.cos(phi)])


def old_manual_scale(ellipse, t):
    """The old two-click arithmetic: centre -> one rim click, as a circle."""
    r = np.hypot(*(rim_point(ellipse, t) - np.array(ellipse["centre"])))
    return 2.0 * r / COIN_DIAMETER_CM


def new_manual_scale(rect, ellipse, t0, jitter):
    """The new four-click arithmetic: centre + 3 rim clicks -> ellipse."""
    centre = tuple(ellipse["centre"])
    pts = [rim_point(ellipse, t0 + k * 2.0 * np.pi / 3) + jitter[k]
           for k in range(3)]
    solved = rect.ellipse_from_centre_and_points(centre, pts)
    if solved is None:
        return None
    return 2.0 * solved[0] / COIN_DIAMETER_CM


def spread(values):
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return float("nan"), float("nan"), float("nan")
    return min(vals), max(vals), (max(vals) - min(vals)) / np.mean(vals) * 100.0


def main(argv):
    path = argv[0] if argv else "data/raw/orange.jpg"
    img = imread(path)
    if img is None:
        print(f"Cannot read image: {path}")
        return 1

    rect = PerspectiveRectifier(COIN_DIAMETER_CM)
    ellipse = rect.detect_coin_ellipse_auto(img)
    if ellipse is None:
        print("Coin ellipse not found -- cannot run the comparison.")
        return 1

    true_scale = 2.0 * ellipse["a"] / COIN_DIAMETER_CM

    print(f"image          : {path}")
    print(f"coin ellipse   : a={ellipse['a']:.1f} b={ellipse['b']:.1f} px  "
          f"(tilt {ellipse['tilt_deg']:.1f} deg, coverage {ellipse['coverage']:.2f})")
    print(f"a / b          : {ellipse['a'] / ellipse['b']:.3f}   "
          f"<- a centre+edge click would be wrong by this factor")
    print(f"correct scale  : {true_scale:.2f} px/cm  (2a / {COIN_DIAMETER_CM} cm)")
    print()

    # automatic path
    auto = CoinDetector.detect_coin_from_array(img)
    auto_scale = auto["pixels_per_cm"]

    # manual paths over many click rotations
    rng = np.random.default_rng(RNG_SEED)
    old_scales = [old_manual_scale(ellipse, 2 * np.pi * i / N_ORIENTATIONS)
                  for i in range(N_ORIENTATIONS)]

    def new_sweep(jitter_sigma):
        scales = []
        for i in range(N_ORIENTATIONS):
            t0 = 2.0 * np.pi * i / N_ORIENTATIONS
            jitter = (rng.normal(0.0, jitter_sigma, size=(3, 2))
                      if jitter_sigma > 0 else np.zeros((3, 2)))
            scales.append(new_manual_scale(rect, ellipse, t0, jitter))
        return scales

    new_exact = new_sweep(0.0)
    new_jittered = new_sweep(CLICK_JITTER_PX / 2.0)

    o_lo, o_hi, o_pct = spread(old_scales)
    e_lo, e_hi, e_pct = spread(new_exact)
    n_lo, n_hi, n_pct = spread(new_jittered)

    print(f"  {'':<38}{'min':>8}{'max':>8}{'spread':>9}")
    print(f"  {'-'*38}{'-'*8}{'-'*8}{'-'*9}")
    print(f"  {'manual OLD (centre + 1 edge click)':<38}"
          f"{o_lo:>8.2f}{o_hi:>8.2f}{o_pct:>8.1f}%")
    print(f"  {'manual NEW, exact clicks':<38}"
          f"{e_lo:>8.2f}{e_hi:>8.2f}{e_pct:>8.2f}%")
    print(f"  {'manual NEW, +-2 px click jitter':<38}"
          f"{n_lo:>8.2f}{n_hi:>8.2f}{n_pct:>8.1f}%")
    print(f"  {'automatic':<38}{auto_scale:>8.2f}{auto_scale:>8.2f}"
          f"{0.0:>8.1f}%")
    print()

    gap_exact = abs(np.mean([v for v in new_exact if v]) - auto_scale)
    gap_jit = abs(np.mean([v for v in new_jittered if v]) - auto_scale)
    gap_old = abs(np.mean(old_scales) - auto_scale)
    print(f"  manual vs automatic gap, OLD : {gap_old:>6.2f} px/cm "
          f"({gap_old / auto_scale * 100:5.1f}%)")
    print(f"  manual vs automatic gap, NEW : {gap_exact:>6.3f} px/cm "
          f"({gap_exact / auto_scale * 100:5.2f}%)  <- exact clicks")
    print(f"                                 {gap_jit:>6.2f} px/cm "
          f"({gap_jit / auto_scale * 100:5.2f}%)  <- +-2 px jitter")
    print()

    ok = e_pct < 0.5 and gap_exact / auto_scale < 0.005
    print(f"  [{'PASS' if ok else 'CHECK'}] with clicks held fixed the two paths "
          f"agree to {e_pct:.2f}%; the {n_pct:.1f}% jitter figure is the user's "
          f"click precision, not the method")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
