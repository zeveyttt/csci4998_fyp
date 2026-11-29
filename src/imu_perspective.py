"""
IMU-driven perspective correction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.image_io import imread, imwrite


# Camera intrinsics

@dataclass
class CameraIntrinsics:
    """Pinhole camera model.  f in pixels, principal point in pixels."""
    fx: float
    fy: float
    cx: float
    cy: float

    def matrix(self) -> np.ndarray:
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    @classmethod
    def from_fov(cls, image_width: int, image_height: int,
                 hfov_deg: float) -> "CameraIntrinsics":
        # Estimate intrinsics from horizontal field of view.
        fx = (image_width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        fy = fx  # assume square pixels
        return cls(fx=fx, fy=fy,
                   cx=image_width / 2.0, cy=image_height / 2.0)

    @classmethod
    def from_exif(cls, image_path: str | Path,
                  image_width: int, image_height: int) -> Optional["CameraIntrinsics"]:
        # Read focal length from EXIF and convert to pixels.

        try:
            from PIL import Image, ExifTags
        except ImportError:
            return None

        try:
            img = Image.open(image_path)
            exif = img.getexif()
        except Exception:
            return None

        # Tag 41989 = FocalLengthIn35mmFilm; 37386 = FocalLength
        f35 = exif.get(41989)
        if not f35:
            return None

        # 36mm is the full-frame width; horizontal FOV = 2*atan(18/f35)
        hfov_deg = 2.0 * math.degrees(math.atan(18.0 / float(f35)))
        return cls.from_fov(image_width, image_height, hfov_deg)


def calibrate_intrinsics_from_checkerboard(
        image_paths: list[str | Path],
        pattern_size: Tuple[int, int] = (9, 6),
        square_size_mm: float = 25.0) -> CameraIntrinsics:
    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)
    objp *= square_size_mm

    obj_points, img_points = [], []
    for p in image_paths:
        img = imread(str(p))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if not ok:
            continue
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                      30, 0.001))
        obj_points.append(objp)
        img_points.append(corners)

    if len(obj_points) < 5:
        raise RuntimeError(
            f"Only {len(obj_points)} usable checkerboard images; need >= 5")

    img = imread(str(image_paths[0]))
    h, w = img.shape[:2]
    _, K, _, _, _ = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None)

    return CameraIntrinsics(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2])


# IMU sample

@dataclass
class ImuSample:
    pitch_deg: float
    roll_deg: float
    yaw_deg: float = 0.0

    def rotation_matrix(self) -> np.ndarray:
        """
        Camera-to-world rotation R from pitch/roll/yaw.
        Returns a 3x3 matrix such that v_world = R @ v_camera.
        """
        p = math.radians(self.pitch_deg)
        r = math.radians(self.roll_deg)
        y = math.radians(self.yaw_deg)

        # Individual rotation matrices
        Rp = np.array([[1, 0, 0],
                       [0, math.cos(p), -math.sin(p)],
                       [0, math.sin(p), math.cos(p)]], dtype=np.float64)
        Rr = np.array([[math.cos(r), 0, math.sin(r)],
                       [0, 1, 0],
                       [-math.sin(r), 0, math.cos(r)]], dtype=np.float64)
        Ry = np.array([[math.cos(y), -math.sin(y), 0],
                       [math.sin(y), math.cos(y), 0],
                       [0, 0, 1]], dtype=np.float64)

        # ZYX order: apply yaw first, then pitch, then roll
        return Rr @ Rp @ Ry


# The rectifier

class ImuPerspectiveRectifier:
    """
    Rectify an image to fronto-parallel view using IMU attitude.

    Parameters
    ----------
    intrinsics : CameraIntrinsics
        Camera model.  Use `from_exif` or `from_fov` if you don't have a
        checkerboard calibration.
    image_size : (width, height)
        Size of the images you will rectify.  Intrinsics are tied to this.
    """

    def __init__(self, intrinsics: CameraIntrinsics,
                 image_size: Tuple[int, int]):
        self.K = intrinsics.matrix()
        self.image_size = image_size

    def homography_from_imu(self, sample: ImuSample) -> np.ndarray:
        R_cam = sample.rotation_matrix()
        R_rect = R_cam.T  # orthonormal -> inverse == transpose

        K_inv = np.linalg.inv(self.K)
        H = self.K @ R_rect @ K_inv

        # Normalise so H[2,2] = 1 (numerically nice, warpPerspective doesn't care)
        if abs(H[2, 2]) > 1e-12:
            H = H / H[2, 2]
        return H

    def rectify(self, image: np.ndarray, sample: ImuSample,
                output_size: Optional[Tuple[int, int]] = None) -> Tuple[np.ndarray, np.ndarray]:
        if image is None:
            raise ValueError("image is None")

        H = self.homography_from_imu(sample)

        if output_size is None:
            # Same trick as perspective.py: warp the corners to find the bounds
            h, w = image.shape[:2]
            corners = np.array([[0, 0], [w, 0], [w, h], [0, h]],
                               dtype=np.float64)
            warped_corners = cv2.perspectiveTransform(
                corners[None, :, :], H)[0]
            out_w = int(round(warped_corners[:, 0].max() -
                              warped_corners[:, 0].min()))
            out_h = int(round(warped_corners[:, 1].max() -
                              warped_corners[:, 1].min()))
            # Shift so the top-left corner lands at (0, 0)
            shift = np.array([[1, 0, -warped_corners[:, 0].min()],
                              [0, 1, -warped_corners[:, 1].min()],
                              [0, 0, 1]], dtype=np.float64)
            H = shift @ H
            output_size = (out_w, out_h)

        warped = cv2.warpPerspective(
            image, H, output_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        return warped, H

    def rectify_with_fallback(self,
                              image: np.ndarray,
                              sample: ImuSample,
                              max_tilt_deg: float = 60.0
                              ) -> Tuple[np.ndarray, np.ndarray, bool]:
        tilt = max(abs(sample.pitch_deg), abs(sample.roll_deg))
        if tilt > max_tilt_deg:
            return image, np.eye(3, dtype=np.float64), False
        warped, H = self.rectify(image, sample)
        return warped, H, True


# read an IMU sample from a Sensor Logger CSV
def load_imu_sample_from_csv(csv_path: str | Path,
                             photo_time_s: Optional[float] = None
                             ) -> ImuSample:
    import csv as _csv

    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = _csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError(f"{csv_path} is empty")

    # Sensor Logger column names vary slightly by version; accept both
    def pick(row, *names):
        for n in names:
            if n in row and row[n] not in ("", None):
                return float(row[n])
        return None

    # Find the row closest to the photo time
    if photo_time_s is not None:
        def time_of(row):
            t = pick(row, "time", "seconds_elapsed", "timestamp")
            return t if t is not None else 0.0
        best = min(rows, key=lambda r: abs(time_of(r) - photo_time_s))
    else:
        best = rows[-1]

    pitch = pick(best, "pitch", "pitch_deg", "Pitch")
    roll = pick(best, "roll", "roll_deg", "Roll")
    yaw = pick(best, "yaw", "yaw_deg", "Yaw") or 0.0

    if pitch is None or roll is None:
        raise ValueError(
            f"{csv_path} has no pitch/roll columns; "
            f"available: {list(rows[0].keys())}")

    return ImuSample(pitch_deg=pitch, roll_deg=roll, yaw_deg=yaw)


# CLI demo

def main(argv):
    """
    Demo:  python scripts/imu_rectify.py <image> <orientation.csv> [photo_time]

    If the EXIF has a focal length, intrinsics come from it; otherwise fall
    back to a 65 deg horizontal FOV guess.
    """
    if len(argv) < 2:
        print(__doc__)
        return 1

    image_path = argv[0]
    csv_path = argv[1]
    photo_time = float(argv[2]) if len(argv) > 2 else None

    img = imread(image_path)
    if img is None:
        print(f"cannot read {image_path}")
        return 1
    h, w = img.shape[:2]

    intr = CameraIntrinsics.from_exif(image_path, w, h)
    if intr is None:
        print("EXIF focal length missing; falling back to 65 deg HFOV")
        intr = CameraIntrinsics.from_fov(w, h, 65.0)
    print(f"intrinsics: fx={intr.fx:.1f} fy={intr.fy:.1f} "
          f"cx={intr.cx:.1f} cy={intr.cy:.1f}")

    sample = load_imu_sample_from_csv(csv_path, photo_time)
    print(f"IMU sample: pitch={sample.pitch_deg:.2f} "
          f"roll={sample.roll_deg:.2f} yaw={sample.yaw_deg:.2f}")

    rect = ImuPerspectiveRectifier(intr, image_size=(w, h))
    warped, H, ok = rect.rectify_with_fallback(img, sample)
    print(f"rectified: {ok}  output size {warped.shape[1]}x{warped.shape[0]}")

    out_path = Path("output") / (Path(image_path).stem + "_imu_rectified.jpg")
    imwrite(str(out_path), warped)
    print(f"wrote {out_path}")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))