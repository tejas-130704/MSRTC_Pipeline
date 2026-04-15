import os
from flask import Blueprint, render_template, send_from_directory, current_app

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
def index():
    return render_template("index.html")


@dashboard_bp.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(current_app.config["OUTPUT_FOLDER"], filename)
