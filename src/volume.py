import numpy as np


class VolumeCalculator:
    # Estimate food volume (cm³) from 2D area (cm²)
    def __init__(self, method="area_height"):
        self.method = method

    def estimate(self, area_cm2, height_cm=None):
        if self.method == "area_height":
            if height_cm is None:
                raise ValueError("height_cm required for area_height method")
            print("Use area_height")
            return area_cm2 * height_cm

        if self.method == "sphere":
            radius_cm = np.sqrt(area_cm2 / np.pi)
            return (4.0 / 3.0) * np.pi * radius_cm ** 3

        raise ValueError(f"Unknown method: {self.method}")


def pixel_area_to_cm2(pixel_area, pixels_per_cm):
    # Convert pixel area to cm² using the coin scale
    return pixel_area / (pixels_per_cm ** 2)