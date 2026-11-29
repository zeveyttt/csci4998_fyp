"""
Monocular depth based food height estimation
"""

from __future__ import annotations

import cv2
import numpy as np


class DepthEstimator:
    """Returns a relative depth map (H, W float32), monotonic with distance."""

    def predict(self, image_bgr: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class TransformersDepthEstimator(DepthEstimator):
    """Depth Anything V2 (or other HF depth-estimation pipeline) estimator."""

    def __init__(self, model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"):
        self.model_id = model_id
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            import torch
            from transformers import pipeline

            self._pipe = pipeline(
                "depth-estimation",
                model=self.model_id,
                device=0 if torch.cuda.is_available() else -1,
            )
        return self._pipe

    def predict(self, image_bgr: np.ndarray) -> np.ndarray:
        from PIL import Image

        rgb = np.ascontiguousarray(image_bgr[..., ::-1])
        out = self._load()(Image.fromarray(rgb))
        depth = out["predicted_depth"]
        if hasattr(depth, "detach"):
            depth = depth.detach().cpu().numpy()
        depth = np.asarray(depth, dtype=np.float32)
        if depth.shape[:2] != image_bgr.shape[:2]:
            depth = cv2.resize(
                depth,
                (image_bgr.shape[1], image_bgr.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        return depth


def metric_scale_from_coin(depth: np.ndarray, coin_mask: np.ndarray,
                           coin_diameter_cm: float, f_px: float,
                           coin_diameter_px: float) -> float:
    """cm per raw-depth-unit, anchored by the coin's known diameter + focal."""
    d_coin = float(np.median(depth[coin_mask > 0]))
    if d_coin <= 0:
        raise ValueError("coin region is empty in the depth map")
    z_coin_cm = f_px * coin_diameter_cm / coin_diameter_px
    return z_coin_cm / d_coin


def food_heights_cm(depth_metric: np.ndarray, masks: list[np.ndarray],
                    dilation_px: int = 20) -> list[float]:
    """Per-mask height above the local table plane, in cm."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * dilation_px + 1, 2 * dilation_px + 1)
    )
    heights = []
    for mask in masks:
        m = (mask > 0).astype(np.uint8)
        if m.sum() == 0:
            heights.append(0.0)
            continue
        dilated = cv2.dilate(m, kernel)
        band = (dilated.astype(bool) & ~m.astype(bool)).astype(np.uint8)
        band_vals = depth_metric[band > 0]
        if band_vals.size == 0:
            band_vals = depth_metric[m > 0]
        inside = depth_metric[m > 0]

        table = float(np.median(band_vals))
        lo = float(np.percentile(inside, 2))
        hi = float(np.percentile(inside, 98))
        # Largest deviation from the table reference, orientation-independent.
        heights.append(float(max(table - lo, hi - table)))
    return heights
