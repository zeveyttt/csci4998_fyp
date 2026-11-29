"""
Unicode-safe image I/O.
"""

from pathlib import Path

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread that works with non-ASCII paths. Returns None on failure."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite(path, image, params=None):
    """
    cv2.imwrite that works with non-ASCII paths.
    """
    path = Path(path)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, image, params or [])
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        buf.tofile(str(path))
    except OSError:
        return False
    return True
