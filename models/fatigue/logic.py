"""
logic.py - Time-based fatigue / yawn detection logic.
Uses wall-clock timestamps (time.time()) for duration-aware alerts.
"""

import time
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("fatigue.logic")


@dataclass
class AlertState:
    # Thresholds
    ear_threshold: float = 0.25
    mar_threshold: float = 0.60
    eye_close_duration: float = 1.8     # seconds before drowsiness alert
    yawn_duration: float = 2.0          # seconds before yawn alert
    alert_cooldown: float = 3.0         # min gap between same-type alerts

    # Runtime state
    eye_closed_start: Optional[float] = field(default=None, repr=False)
    mouth_open_start: Optional[float] = field(default=None, repr=False)
    _last_drowsy_alert: float = field(default=0.0, repr=False)
    _last_yawn_alert: float = field(default=0.0, repr=False)

    # Counters (for logging)
    drowsy_count: int = 0
    yawn_count: int = 0

    def update(self, ear: float, mar: float) -> dict:
        """
        Feed current smoothed EAR & MAR.
        Returns dict with keys: drowsy (bool), yawn (bool),
                                eye_dur (float), mouth_dur (float).
        """
        now = time.time()
        result = {"drowsy": False, "yawn": False,
                  "eye_dur": 0.0,  "mouth_dur": 0.0}

        # ── Eyes ──────────────────────────────────────────────────────────────
        if ear < self.ear_threshold:
            if self.eye_closed_start is None:
                self.eye_closed_start = now
            eye_dur = now - self.eye_closed_start
            result["eye_dur"] = eye_dur
            if (eye_dur >= self.eye_close_duration
                    and now - self._last_drowsy_alert >= self.alert_cooldown):
                result["drowsy"] = True
                self._last_drowsy_alert = now
                self.drowsy_count += 1
                logger.warning("DROWSINESS ALERT #%d  (eyes closed %.2fs)",
                               self.drowsy_count, eye_dur)
        else:
            self.eye_closed_start = None

        # ── Mouth ─────────────────────────────────────────────────────────────
        if mar > self.mar_threshold:
            if self.mouth_open_start is None:
                self.mouth_open_start = now
            mouth_dur = now - self.mouth_open_start
            result["mouth_dur"] = mouth_dur
            if (mouth_dur >= self.yawn_duration
                    and now - self._last_yawn_alert >= self.alert_cooldown):
                result["yawn"] = True
                self._last_yawn_alert = now
                self.yawn_count += 1
                logger.warning("YAWN DETECTED #%d  (mouth open %.2fs)",
                               self.yawn_count, mouth_dur)
        else:
            self.mouth_open_start = None

        return result

    def reset(self):
        self.eye_closed_start = None
        self.mouth_open_start = None
