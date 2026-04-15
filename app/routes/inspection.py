import os
import uuid
from flask import Blueprint, render_template, request, jsonify, current_app
from ..queue import get_status, _jobs, _queue, Job, _lock
from ..utils import save_upload, allowed_file, ALLOWED_ALL
from ..pipeline_wrappers import run_bus_inspection

inspection_bp = Blueprint("inspection", __name__)


def _make_runner(file_path, output_base, job_id):
    def _run():
        out_dir = os.path.join(output_base, job_id)
        os.makedirs(out_dir, exist_ok=True)
        result = run_bus_inspection(file_path, out_dir)
        result["annotated_image_url"] = f"/outputs/{job_id}/inspection_annotated.jpg"
        return result
    return _run


@inspection_bp.route("/")
def page():
    return render_template("modules/inspection.html")


@inspection_bp.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not f or not allowed_file(f.filename, ALLOWED_ALL):
        return jsonify({"error": "Invalid file type"}), 400

    file_path = save_upload(f, "inspection")
    job_id = str(uuid.uuid4())
    runner = _make_runner(file_path, current_app.config["OUTPUT_FOLDER"], job_id)
    job = Job(job_id=job_id, module="inspection", fn=runner, args=())
    with _lock:
        _jobs[job_id] = job
    _queue.put(job_id)
    return jsonify({"job_id": job_id})


@inspection_bp.route("/status/<job_id>")
def status(job_id):
    return jsonify(get_status(job_id))
