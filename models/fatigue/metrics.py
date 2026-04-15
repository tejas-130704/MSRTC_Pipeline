"""
metrics.py - Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) calculations
Uses correct MediaPipe Face Mesh landmark indices with NumPy for efficiency.
"""

import numpy as np
from collections import deque


# ── MediaPipe Face Mesh landmark indices ──────────────────────────────────────
# Right eye
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
# Left eye
LEFT_EYE  = [33,  160, 158, 133, 153, 144]
# Mouth (outer lips)
MOUTH     = [61,  39,  0,   269, 291, 405, 17, 181]

# Face width reference points (cheekbones)
FACE_WIDTH_REFS = [234, 454]


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two 2-D points."""
    return np.linalg.norm(a - b)


def compute_ear(landmarks: np.ndarray, indices: list[int]) -> float:
    """
    Eye Aspect Ratio for a 6-point eye.
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    p = landmarks[indices]          # shape (6, 2)
    vertical   = _dist(p[1], p[5]) + _dist(p[2], p[4])
    horizontal = _dist(p[0], p[3])
    return vertical / (2.0 * horizontal + 1e-6)


def compute_mar(landmarks: np.ndarray, indices: list[int]) -> float:
    """
    Mouth Aspect Ratio for an 8-point mouth contour.
    MAR = mean vertical / horizontal
    """
    p = landmarks[indices]          # shape (8, 2)
    v1 = _dist(p[1], p[7])
    v2 = _dist(p[2], p[6])
    v3 = _dist(p[3], p[5])
    h  = _dist(p[0], p[4])
    return (v1 + v2 + v3) / (3.0 * h + 1e-6)


def landmarks_to_xy(face_landmarks, w: int, h: int) -> np.ndarray:
    """Convert MediaPipe NormalizedLandmarkList to pixel-coordinate NumPy array."""
    return np.array(
        [[lm.x * w, lm.y * h] for lm in face_landmarks.landmark],
        dtype=np.float32,
    )


# ── Smoothing ─────────────────────────────────────────────────────────────────

class RollingMean:
    """Moving average over the last N values."""
    def __init__(self, n: int = 5):
        self._buf = deque(maxlen=n)

    def update(self, val: float) -> float:
        self._buf.append(val)
        return float(np.mean(self._buf))

    def reset(self):
        self._buf.clear()
