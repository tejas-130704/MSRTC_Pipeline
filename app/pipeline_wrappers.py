"""
pipeline_wrappers.py
Integration layer between Flask routes and CV pipelines.
Ticket detection uses DeepOCSORT from the notebook.
Fatigue uses the provided logic.py / detector.py / metrics.py.
Bus inspection uses SAM3 text-prompt approach from notebook.
Parking and tracking are stubs.
"""

import os
import csv
import yaml
import time
import json
import logging
import cv2
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict

logger = logging.getLogger("msrtc.pipelines")

# ──────────────────────────────────────────────────────────────────────────────
# Lazy model holders (loaded once, reused)
# ──────────────────────────────────────────────────────────────────────────────
_ticket_model = None
_inspection_model = None
_inspection_processor = None


def _get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_ticket_model():
    global _ticket_model
    if _ticket_model is None:
        from ultralytics import YOLO
        model_path = os.environ.get("TICKET_MODEL_PATH", "models/head_model/medium.pt")
        if not os.path.exists(model_path):
            logger.warning("Ticket model not found at %s — using yolov8n as fallback", model_path)
            model_path = "yolov8n.pt"
        _ticket_model = YOLO(model_path)
        _ticket_model.to(_get_device())
        logger.info("Ticket/head model loaded: %s", model_path)
    return _ticket_model


def _ensure_deepsort_config(config_path: str = "models/my_deepocsort.yaml"):
    if not os.path.exists(config_path):
        os.makedirs(os.path.dirname(config_path) or ".", exist_ok=True)
        config = {
            "tracker_type": "deepocsort",
            "max_age": 30,
            "min_hits": 3,
            "iou_threshold": 0.3,
            "delta_t": 3,
            "inertia": 0.2,
            "asso_func": "iou",
            "with_reid": False,
            "appearance_thresh": 0.25,
            "proximity_thresh": 0.5,
            "use_byte": False,
            "fuse_score": True,
        }
        with open(config_path, "w") as f:
            yaml.dump(config, f, sort_keys=False)
    return config_path


# ──────────────────────────────────────────────────────────────────────────────
# 1. Ticket / Revenue Leakage Detection  (DeepSORT/DeepOCSORT)
# ──────────────────────────────────────────────────────────────────────────────

CONF = 0.5
IOU = 0.45
IMGSZ = 640
INTERVAL_SEC = 10
TARGET_CLS = 0


def _draw_box_id(frame, x1, y1, x2, y2, track_id, conf):
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
    label = f"ID:{track_id} {conf:.2f}"
    cv2.putText(frame, label, (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)


def _draw_hud(frame, count, ts):
    cv2.putText(frame, f"DeepSORT | t={ts:.1f}s | active={count}",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2, cv2.LINE_AA)


def _make_writer(path, fps, w, h):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(path), fourcc, fps, (w, h))


def _bucket_index(ts, interval):
    return int(ts // interval) if interval > 0 else 0


def _write_csv(path, buckets, interval, duration):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bucket_index", "time_start_sec", "time_end_sec", "unique_ids", "max_simultaneous"])
        for bidx in sorted(buckets):
            b = buckets[bidx]
            t0 = bidx * interval
            t1 = min((bidx + 1) * interval, duration) if interval > 0 else duration
            w.writerow([bidx, f"{t0:.3f}", f"{t1:.3f}", len(b["ids"]), b["max_sim"]])


def run_ticket_detection(video_path: str, output_dir: str) -> dict:
    model = _load_ticket_model()
    device = _get_device()
    tracker_cfg = _ensure_deepsort_config()

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(output_dir, exist_ok=True)
    out_video_path = os.path.join(output_dir, "ticket_annotated.mp4")
    out_csv_path = os.path.join(output_dir, "ticket_counts.csv")

    writer = _make_writer(out_video_path, fps, W, H)
    buckets = defaultdict(lambda: {"ids": set(), "max_sim": 0})

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ts = frame_idx / fps
        bidx = _bucket_index(ts, INTERVAL_SEC)

        results = model.track(
            frame,
            conf=CONF, iou=IOU, imgsz=IMGSZ,
            classes=[TARGET_CLS],
            tracker=tracker_cfg,
            device=device,
            persist=True,
            verbose=False,
        )
        r = results[0]
        vis = frame.copy()
        active_ids = set()

        if r.boxes is not None and r.boxes.id is not None:
            xyxy = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            for i in range(len(ids)):
                if clss[i] != TARGET_CLS:
                    continue
                x1, y1, x2, y2 = map(int, xyxy[i])
                _draw_box_id(vis, x1, y1, x2, y2, ids[i], confs[i])
                active_ids.add(ids[i])

        b = buckets[bidx]
        b["ids"].update(active_ids)
        b["max_sim"] = max(b["max_sim"], len(active_ids))
        _draw_hud(vis, len(active_ids), ts)
        writer.write(vis)
        frame_idx += 1

    cap.release()
    writer.release()
    duration = frame_idx / fps
    _write_csv(out_csv_path, buckets, INTERVAL_SEC, duration)

    total_unique = sum(len(b["ids"]) for b in buckets.values())
    bucket_data = []
    for bidx in sorted(buckets):
        b = buckets[bidx]
        bucket_data.append({
            "bucket": bidx,
            "time_start": round(bidx * INTERVAL_SEC, 1),
            "unique_ids": len(b["ids"]),
            "max_sim": b["max_sim"],
        })

    return {
        "annotated_video": out_video_path,
        "csv_path": out_csv_path,
        "total_unique_passengers": total_unique,
        "total_frames": frame_idx,
        "duration_sec": round(duration, 2),
        "buckets": bucket_data,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 2. Driver Fatigue Detection  (from logic.zip)
# ──────────────────────────────────────────────────────────────────────────────

def run_fatigue_detection(frame: np.ndarray, detector, alert_state) -> dict:
    """
    Process one frame.
    detector   : FatigueDetector instance (kept alive in fatigue route)
    alert_state: AlertState instance (kept alive in fatigue route)
    Returns annotation dict for SSE response.
    """
    result = detector.process(frame)
    if result["found"]:
        state = alert_state.update(result["ear"], result["mar"])
        return {
            "found": True,
            "ear": round(result["ear"], 3),
            "mar": round(result["mar"], 3),
            "drowsy": state["drowsy"],
            "yawn": state["yawn"],
            "eye_dur": round(state.get("eye_dur", 0.0), 2),
            "mouth_dur": round(state.get("mouth_dur", 0.0), 2),
            "drowsy_count": alert_state.drowsy_count,
            "yawn_count": alert_state.yawn_count,
        }
    alert_state.reset()
    return {"found": False, "ear": 0.0, "mar": 0.0, "drowsy": False, "yawn": False,
            "drowsy_count": alert_state.drowsy_count, "yawn_count": alert_state.yawn_count}


# ──────────────────────────────────────────────────────────────────────────────
# 3. Bus Inspection  (SAM3 text-prompt segmentation)
# ──────────────────────────────────────────────────────────────────────────────

INSPECTION_PROMPTS = [
    "dent on bus",
    "scratch on bus",
    "crack on bus",
    "shattered glass of bus",
    "broken lamp of bus",
    "broken head light of bus",
    "Punctured tire",
    "Broken window of bus",
    "Broken Windshield",
    "broken bumper",
]


def _load_inspection_model():
    global _inspection_model, _inspection_processor
    if _inspection_model is None:
        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            logger.info("Loading SAM3 model for bus inspection...")
            _inspection_model = build_sam3_image_model()
            _inspection_processor = Sam3Processor(_inspection_model)
            logger.info("SAM3 model loaded.")
        except Exception as e:
            logger.warning("SAM3 not available: %s — inspection will use stub mode", e)
    return _inspection_model, _inspection_processor


def run_bus_inspection(file_path: str, output_dir: str) -> dict:
    from PIL import Image as PILImage

    os.makedirs(output_dir, exist_ok=True)
    model, processor = _load_inspection_model()

    image = PILImage.open(file_path).convert("RGB")
    width, height = image.size
    issues = []

    if model is not None and processor is not None:
        inference_state = processor.set_image(image)
        for prompt in INSPECTION_PROMPTS:
            try:
                processor.reset_all_prompts(inference_state)
                inference_state = processor.set_text_prompt(state=inference_state, prompt=prompt)
                # Check if mask has significant area
                if hasattr(inference_state, "masks") and inference_state.masks is not None:
                    mask = np.array(inference_state.masks)
                    if mask.sum() > 500:
                        issues.append({"label": prompt, "detected": True, "confidence": "high"})
                    else:
                        issues.append({"label": prompt, "detected": False, "confidence": "low"})
                else:
                    issues.append({"label": prompt, "detected": False, "confidence": "none"})
            except Exception as e:
                logger.error("Inspection prompt '%s' failed: %s", prompt, e)
                issues.append({"label": prompt, "detected": False, "error": str(e)})
    else:
        # Stub: return all prompts as not detected
        for prompt in INSPECTION_PROMPTS:
            issues.append({"label": prompt, "detected": False, "confidence": "model_unavailable"})

    detected = [i for i in issues if i.get("detected")]

    # Save annotated image (overlay detected labels on image)
    import cv2 as _cv2
    img_cv = _cv2.cvtColor(np.array(image), _cv2.COLOR_RGB2BGR)
    y_pos = 30
    for item in detected:
        _cv2.putText(img_cv, f"[!] {item['label']}", (10, y_pos),
                     _cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, _cv2.LINE_AA)
        y_pos += 30

    out_img_path = os.path.join(output_dir, "inspection_annotated.jpg")
    _cv2.imwrite(out_img_path, img_cv)

    return {
        "annotated_image": out_img_path,
        "issues": issues,
        "detected_count": len(detected),
        "total_checks": len(INSPECTION_PROMPTS),
        "image_size": f"{width}x{height}",
    }


# ──────────────────────────────────────────────────────────────────────────────
# 4. Bus Tracking (stub — plug real pipeline here)
# ──────────────────────────────────────────────────────────────────────────────

def run_bus_tracking(video_path: str, output_dir: str) -> dict:
    """
    Stub. Replace with real tracking pipeline.
    """
    return {
        "status": "stub",
        "message": "Plug real bus tracking pipeline into run_bus_tracking()",
        "video_path": video_path,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 5. Illegal Parking Detection (stub — plug real pipeline here)
# ──────────────────────────────────────────────────────────────────────────────

def run_illegal_parking(video_path: str, output_dir: str) -> dict:
    """
    Stub. Replace with real illegal parking pipeline.
    """
    return {
        "status": "stub",
        "message": "Plug real illegal parking pipeline into run_illegal_parking()",
        "video_path": video_path,
    }
