import os
from flask import Flask
from flask_cors import CORS

from .routes.dashboard import dashboard_bp
from .routes.ticket import ticket_bp
from .routes.fatigue import fatigue_bp
from .routes.inspection import inspection_bp
from .routes.tracking import tracking_bp
from .routes.parking import parking_bp
from .workers import start_worker


def create_app():
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "msrtc-secret-key-2025")
    app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads")
    app.config["OUTPUT_FOLDER"] = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
    app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["OUTPUT_FOLDER"], exist_ok=True)

    CORS(app)

    app.register_blueprint(dashboard_bp)
    app.register_blueprint(ticket_bp, url_prefix="/ticket")
    app.register_blueprint(fatigue_bp, url_prefix="/fatigue")
    app.register_blueprint(inspection_bp, url_prefix="/inspection")
    app.register_blueprint(tracking_bp, url_prefix="/tracking")
    app.register_blueprint(parking_bp, url_prefix="/parking")

    start_worker()
    return app
