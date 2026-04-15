"""
detector.py - MediaPipe Face Mesh wrapper.
Processes frames and returns per-face metrics.
"""

import cv2
import numpy as np
import mediapipe as mp

from metrics import (
    landmarks_to_xy,
    compute_ear, compute_mar,
    RollingMean,
    RIGHT_EYE, LEFT_EYE, MOUTH, FACE_WIDTH_REFS,
)


class FatigueDetector:
    def __init__(
        self,
        max_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
        smoothing_n: int = 5,
    ):
        self._mp_fm = mp.solutions.face_mesh
        self._face_mesh = self._mp_fm.FaceMesh(
            max_num_faces=max_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._ear_smooth = RollingMean(smoothing_n)
        self._mar_smooth = RollingMean(smoothing_n)

    # ── public API ────────────────────────────────────────────────────────────

    def process(self, bgr_frame: np.ndarray) -> dict:
        """
        Run face-mesh on one BGR frame.

        Returns dict:
            found   : bool
            ear     : float   (smoothed)
            mar     : float   (smoothed)
            landmarks: np.ndarray | None   (Nx2 pixel coords)
        """
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return {"found": False, "ear": 0.0, "mar": 0.0, "landmarks": None}

        # Pick largest face (closest to camera)
        face = self._largest_face(results.multi_face_landmarks, w, h)
        lm = landmarks_to_xy(face, w, h)

        raw_ear = (compute_ear(lm, RIGHT_EYE) + compute_ear(lm, LEFT_EYE)) / 2.0
        raw_mar = compute_mar(lm, MOUTH)

        ear = self._ear_smooth.update(raw_ear)
        mar = self._mar_smooth.update(raw_mar)

        return {"found": True, "ear": ear, "mar": mar, "landmarks": lm}

    def close(self):
        self._face_mesh.close()

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _largest_face(faces, w: int, h: int):
        """Return face with the largest inter-cheek distance (proxy for size)."""
        if len(faces) == 1:
            return faces[0]
        best, best_d = faces[0], 0.0
        for face in faces:
            lm = landmarks_to_xy(face, w, h)
            d = np.linalg.norm(lm[FACE_WIDTH_REFS[0]] - lm[FACE_WIDTH_REFS[1]])
            if d > best_d:
                best, best_d = face, d
        return best
