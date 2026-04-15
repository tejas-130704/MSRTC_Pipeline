import os
import uuid
from flask import Blueprint, render_template, request, jsonify, current_app
from ..queue import get_status, _jobs, _queue, Job, _lock
from ..utils import save_upload, allowed_file, ALLOWED_VIDEO
from ..pipeline_wrappers import run_bus_tracking

tracking_bp = Blueprint("tracking", __name__)


def _make_runner(video_path, output_base, job_id):
    def _run():
        out_dir = os.path.join(output_base, job_id)
        os.makedirs(out_dir, exist_ok=True)
        return run_bus_tracking(video_path, out_dir)
    return _run


@tracking_bp.route("/")
def page():
    return render_template("modules/tracking.html")


@tracking_bp.route("/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["video"]
    if not f or not allowed_file(f.filename, ALLOWED_VIDEO):
        return jsonify({"error": "Invalid file type"}), 400

    video_path = save_upload(f, "tracking")
    job_id = str(uuid.uuid4())
    runner = _make_runner(video_path, current_app.config["OUTPUT_FOLDER"], job_id)
    job = Job(job_id=job_id, module="tracking", fn=runner, args=())
    with _lock:
        _jobs[job_id] = job
    _queue.put(job_id)
    return jsonify({"job_id": job_id})


@tracking_bp.route("/status/<job_id>")
def status(job_id):
    return jsonify(get_status(job_id))


@tracking_bp.route("/live_data")
def live_data():
    # Simulated yard data — replace with real tracking feed
    import random, time
    buses = []
    statuses = ["active", "idle", "maintenance"]
    for i in range(1, 9):
        buses.append({
            "id": f"BUS-{1000 + i}",
            "lat": 19.876 + random.uniform(-0.02, 0.02),
            "lng": 75.343 + random.uniform(-0.02, 0.02),
            "status": random.choice(statuses),
            "speed": random.randint(0, 60) if random.random() > 0.3 else 0,
            "route": f"Route {random.randint(1, 20)}",
        })
    return jsonify({"buses": buses, "ts": int(time.time())})
