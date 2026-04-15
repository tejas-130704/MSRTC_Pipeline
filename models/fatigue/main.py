"""
main.py - Real-time driver fatigue detection pipeline.
Usage:
    python main.py                  # webcam (index 0)
    python main.py --source 1       # webcam index 1
    python main.py --source video.mp4
    python main.py --no-alarm       # disable audio
"""

import argparse
import logging
import sys
import time
import threading
import cv2
import numpy as np

from detector import FatigueDetector
from logic import AlertState

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("fatigue_events.log"),
    ],
)
logger = logging.getLogger("fatigue.main")


# ── Alarm (non-blocking) ──────────────────────────────────────────────────────

def _beep_thread():
    """Play a system beep without blocking the main thread."""
    try:
        import winsound
        winsound.Beep(1000, 500)
    except ImportError:
        try:
            import os
            os.system("paplay /usr/share/sounds/freedesktop/stereo/bell.oga 2>/dev/null"
                      " || paplay /usr/share/sounds/alsa/Front_Left.wav 2>/dev/null"
                      " || afplay /System/Library/Sounds/Ping.aiff 2>/dev/null")
        except Exception:
            print("\a", end="", flush=True)   # terminal bell as last resort


def trigger_alarm():
    t = threading.Thread(target=_beep_thread, daemon=True)
    t.start()


# ── Drawing helpers ───────────────────────────────────────────────────────────

FONT       = cv2.FONT_HERSHEY_DUPLEX
GREEN      = (0, 220, 80)
YELLOW     = (0, 210, 255)
RED        = (30,  30, 240)
WHITE      = (230, 230, 230)
DARK_GRAY  = (30,  30,  30)
ALPHA      = 0.55          # overlay transparency


def _overlay_rect(frame, x1, y1, x2, y2, color=DARK_GRAY, alpha=ALPHA):
    sub = frame[y1:y2, x1:x2]
    rect = np.full_like(sub, color)
    cv2.addWeighted(rect, alpha, sub, 1 - alpha, 0, sub)


def draw_hud(frame: np.ndarray, ear: float, mar: float,
             state: dict, alert_state: AlertState, fps: float):
    h, w = frame.shape[:2]

    # Semi-transparent sidebar
    _overlay_rect(frame, 0, 0, 220, h)

    # ── Metrics panel ────────────────────────────────────────────────────────
    y = 30
    cv2.putText(frame, "DRIVER MONITOR", (8, y), FONT, 0.55, WHITE, 1, cv2.LINE_AA)

    y += 30
    ear_col = RED if ear < alert_state.ear_threshold else GREEN
    cv2.putText(frame, f"EAR : {ear:.3f}", (8, y), FONT, 0.52, ear_col, 1, cv2.LINE_AA)

    y += 25
    mar_col = YELLOW if mar > alert_state.mar_threshold else GREEN
    cv2.putText(frame, f"MAR : {mar:.3f}", (8, y), FONT, 0.52, mar_col, 1, cv2.LINE_AA)

    y += 25
    cv2.putText(frame, f"FPS : {fps:.1f}", (8, y), FONT, 0.50, WHITE, 1, cv2.LINE_AA)

    # ── Timers ───────────────────────────────────────────────────────────────
    eye_dur   = state.get("eye_dur",   0.0)
    mouth_dur = state.get("mouth_dur", 0.0)

    if eye_dur > 0:
        y += 30
        cv2.putText(frame, f"Eye  {eye_dur:.1f}s /{alert_state.eye_close_duration}s",
                    (8, y), FONT, 0.46, YELLOW, 1, cv2.LINE_AA)

    if mouth_dur > 0:
        y += 25
        cv2.putText(frame, f"Yawn {mouth_dur:.1f}s /{alert_state.yawn_duration}s",
                    (8, y), FONT, 0.46, YELLOW, 1, cv2.LINE_AA)

    # ── Alert banners ────────────────────────────────────────────────────────
    banner_y = h // 3
    if state.get("drowsy"):
        _overlay_rect(frame, 220, banner_y - 40, w, banner_y + 20, (0, 0, 180), 0.7)
        cv2.putText(frame, "!! DROWSINESS ALERT !!",
                    (240, banner_y), FONT, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

    if state.get("yawn"):
        _overlay_rect(frame, 220, banner_y + 40, w, banner_y + 100, (0, 100, 160), 0.7)
        cv2.putText(frame, "YAWN DETECTED",
                    (240, banner_y + 85), FONT, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    # ── Alert counts (bottom-left) ────────────────────────────────────────────
    cv2.putText(frame, f"Drowsy: {alert_state.drowsy_count}",
                (8, h - 50), FONT, 0.48, RED, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Yawns : {alert_state.yawn_count}",
                (8, h - 28), FONT, 0.48, YELLOW, 1, cv2.LINE_AA)


# ── Main loop ─────────────────────────────────────────────────────────────────

def run(source, use_alarm: bool):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Cannot open source: %s", source)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # reduce latency
    detector     = FatigueDetector()
    alert_state  = AlertState()

    fps_timer    = time.time()
    frame_count  = 0
    fps          = 0.0
    last_state   = {}

    logger.info("Starting fatigue detection. Press Q to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.info("Stream ended.")
                break

            # ── FPS calculation ───────────────────────────────────────────────
            frame_count += 1
            now = time.time()
            elapsed = now - fps_timer
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_timer   = now

            # ── Detection ────────────────────────────────────────────────────
            result = detector.process(frame)

            if result["found"]:
                state = alert_state.update(result["ear"], result["mar"])
                last_state = state

                if use_alarm and (state["drowsy"] or state["yawn"]):
                    trigger_alarm()
            else:
                # No face: reset timers
                alert_state.reset()
                last_state = {}
                cv2.putText(frame, "No face detected", (10, 40),
                            FONT, 0.7, WHITE, 1, cv2.LINE_AA)

            # ── HUD ──────────────────────────────────────────────────────────
            draw_hud(frame,
                     result["ear"], result["mar"],
                     last_state, alert_state, fps)

            cv2.imshow("Driver Fatigue Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()
        logger.info("Session ended. Drowsy: %d  Yawns: %d",
                    alert_state.drowsy_count, alert_state.yawn_count)


# ── Entry point ───────────────────────────────────────────────────────────────

def _parse_source(s: str):
    try:
        return int(s)
    except ValueError:
        return s


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-time driver fatigue detection")
    parser.add_argument("--source",   default="0",  help="Camera index or video path")
    parser.add_argument("--no-alarm", action="store_true", help="Disable audio alarm")
    args = parser.parse_args()

    run(_parse_source(args.source), not args.no_alarm)
