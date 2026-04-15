import os
import uuid
from werkzeug.utils import secure_filename
from flask import current_app

ALLOWED_VIDEO = {"mp4", "avi", "mov", "mkv"}
ALLOWED_IMAGE = {"jpg", "jpeg", "png", "bmp", "webp"}
ALLOWED_ALL = ALLOWED_VIDEO | ALLOWED_IMAGE


def allowed_file(filename, allowed=ALLOWED_ALL):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed


def save_upload(file, subfolder="") -> str:
    ext = file.filename.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    folder = os.path.join(current_app.config["UPLOAD_FOLDER"], subfolder)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, unique_name)
    file.save(path)
    return path


def make_output_dir(job_id: str) -> str:
    folder = os.path.join(current_app.config["OUTPUT_FOLDER"], job_id)
    os.makedirs(folder, exist_ok=True)
    return folder


def rel_output(abs_path: str) -> str:
    """Return URL-safe relative path for output files."""
    base = current_app.config["OUTPUT_FOLDER"]
    return "/outputs/" + os.path.relpath(abs_path, base).replace("\\", "/")
