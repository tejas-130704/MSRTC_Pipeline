import time
import json
import base64
import threading
import cv2
import numpy as np
from flask import Blueprint, render_template, Response, jsonify, stream_with_context

fatigue_bp = Blueprint("fatigue", __name__)

# Per-session state (single camera assumed on Jetson)
_session = {
    "active": False,
    "detector": None,
    "alert_state": None,
    "lock": threading.Lock(),
    "last_frame_data": None,
    "last_status": {},
}

THROTTLE_SEC = 0.1  # ~10 fps cap to not overload Jetson


def _init_fatigue_components():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../models/fatigue"))
    from detector import FatigueDetector
    from logic import AlertState
    return FatigueDetector(), AlertState()


def _camera_loop(source):
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    with _session["lock"]:
        _session["detector"], _session["alert_state"] = _init_fatigue_components()
        _session["active"] = True

    from ..pipeline_wrappers import run_fatigue_detection as _rfd
    # Import locally to avoid circular
    import importlib, sys
    sys.path.insert(0, "app")
    from app.pipeline_wrappers import run_fatigue_detection

    last_time = 0.0
    try:
        while _session["active"]:
            ret, frame = cap.read()
            if not ret:
                break

            now = time.time()
            if now - last_time < THROTTLE_SEC:
                time.sleep(0.01)
                continue
            last_time = now

            with _session["lock"]:
                det = _session["detector"]
                ast = _session["alert_state"]

            status = run_fatigue_detection(frame, det, ast)

            # Draw HUD on frame
            _draw_fatigue_hud(frame, status)

            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            with _session["lock"]:
                _session["last_frame_data"] = buf.tobytes()
                _session["last_status"] = status
    finally:
        cap.release()
        with _session["lock"]:
            _session["active"] = False
            if _session["detector"]:
                _session["detector"].close()
                _session["detector"] = None


def _draw_fatigue_hud(frame, status):
    GREEN = (0, 220, 80)
    RED = (30, 30, 240)
    YELLOW = (0, 210, 255)
    WHITE = (230, 230, 230)
    FONT = cv2.FONT_HERSHEY_DUPLEX

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (220, frame.shape[0]), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    y = 30
    cv2.putText(frame, "DRIVER MONITOR", (8, y), FONT, 0.55, WHITE, 1, cv2.LINE_AA)
    y += 30
    ear = status.get("ear", 0.0)
    mar = status.get("mar", 0.0)
    ear_col = RED if ear < 0.25 else GREEN
    cv2.putText(frame, f"EAR : {ear:.3f}", (8, y), FONT, 0.52, ear_col, 1, cv2.LINE_AA)
    y += 25
    mar_col = YELLOW if mar > 0.60 else GREEN
    cv2.putText(frame, f"MAR : {mar:.3f}", (8, y), FONT, 0.52, mar_col, 1, cv2.LINE_AA)
    y += 25
    cv2.putText(frame, f"Drowsy: {status.get('drowsy_count', 0)}", (8, y), FONT, 0.48, RED, 1, cv2.LINE_AA)
    y += 22
    cv2.putText(frame, f"Yawns : {status.get('yawn_count', 0)}", (8, y), FONT, 0.48, YELLOW, 1, cv2.LINE_AA)

    h = frame.shape[0]
    if status.get("drowsy"):
        cv2.rectangle(frame, (220, h // 3 - 40), (frame.shape[1], h // 3 + 20), (0, 0, 180), -1)
        cv2.putText(frame, "!! DROWSINESS ALERT !!", (240, h // 3), FONT, 1.0, WHITE, 2, cv2.LINE_AA)
    if status.get("yawn"):
        cv2.rectangle(frame, (220, h // 3 + 40), (frame.shape[1], h // 3 + 100), (0, 100, 160), -1)
        cv2.putText(frame, "YAWN DETECTED", (240, h // 3 + 85), FONT, 1.0, WHITE, 2, cv2.LINE_AA)


@fatigue_bp.route("/")
def page():
    return render_template("modules/fatigue.html")


@fatigue_bp.route("/start", methods=["POST"])
def start():
    with _session["lock"]:
        if _session["active"]:
            return jsonify({"status": "already_running"})

    source = 0  # Default webcam; override via env CAM_SOURCE
    import os
    src = os.environ.get("CAM_SOURCE", "0")
    try:
        source = int(src)
    except ValueError:
        source = src

    t = threading.Thread(target=_camera_loop, args=(source,), daemon=True)
    t.start()
    return jsonify({"status": "started"})


@fatigue_bp.route("/stop", methods=["POST"])
def stop():
    with _session["lock"]:
        _session["active"] = False
    return jsonify({"status": "stopped"})


@fatigue_bp.route("/stream")
def stream():
    def generate():
        while True:
            with _session["lock"]:
                active = _session["active"]
                frame_data = _session.get("last_frame_data")
            if not active:
                break
            if frame_data:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_data + b"\r\n")
            time.sleep(0.05)

    return Response(stream_with_context(generate()),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@fatigue_bp.route("/status_json")
def status_json():
    with _session["lock"]:
        return jsonify({
            "active": _session["active"],
            **_session.get("last_status", {}),
        })
