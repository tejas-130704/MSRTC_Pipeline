import os
import uuid
from flask import Blueprint, render_template, request, jsonify, current_app
from ..queue import get_status, _jobs, _queue, Job, _lock
from ..utils import save_upload, allowed_file, ALLOWED_VIDEO
from ..pipeline_wrappers import run_illegal_parking

parking_bp = Blueprint("parking", __name__)


def _make_runner(video_path, output_base, job_id):
    def _run():
        out_dir = os.path.join(output_base, job_id)
        os.makedirs(out_dir, exist_ok=True)
        return run_illegal_parking(video_path, out_dir)
    return _run


@parking_bp.route("/")
def page():
    return render_template("modules/parking.html")


@parking_bp.route("/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["video"]
    if not f or not allowed_file(f.filename, ALLOWED_VIDEO):
        return jsonify({"error": "Invalid file type"}), 400

    video_path = save_upload(f, "parking")
    job_id = str(uuid.uuid4())
    runner = _make_runner(video_path, current_app.config["OUTPUT_FOLDER"], job_id)
    job = Job(job_id=job_id, module="parking", fn=runner, args=())
    with _lock:
        _jobs[job_id] = job
    _queue.put(job_id)
    return jsonify({"job_id": job_id})


@parking_bp.route("/status/<job_id>")
def status(job_id):
    return jsonify(get_status(job_id))
