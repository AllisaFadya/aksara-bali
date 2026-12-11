from flask import Flask
import os
import json

from routes.dashboard import dashboard_bp
from routes.transliterasi import transliterasi_bp
from routes.cara_penggunaan import cara_penggunaan_bp
from routes.feedback import feedback_bp
from utils.predictor import AksaraPredictor

# Variabel global untuk menyimpan model & predictor (diisi saat create_app)
MODEL = None
IDX_TO_LABEL = None
PREDICTOR = None


def create_app():
    app = Flask(__name__)

    # =========================
    # KONFIGURASI DASAR
    # =========================
    app.config["UPLOAD_FOLDER"] = os.path.join("static", "uploads")
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

    if not os.path.exists(app.config["UPLOAD_FOLDER"]):
        os.makedirs(app.config["UPLOAD_FOLDER"])

    # =========================
    # LOAD MODEL & CLASS INDEX
    # =========================
    MODEL_PATH = os.path.join("model", "model_aksara_bali_savedmodel")
    CLASS_INDEX_PATH = os.path.join("model", "class_indices.json")

    print("Loading model...")
    with open(CLASS_INDEX_PATH, encoding="utf-8") as f:
        class_indices = json.load(f)

    idx_to_label = {int(v): k for k, v in class_indices.items()}

    predictor = AksaraPredictor(MODEL_PATH, idx_to_label)
    predictor.warmup()

    global MODEL, IDX_TO_LABEL, PREDICTOR
    MODEL = predictor.saved_model
    IDX_TO_LABEL = idx_to_label
    PREDICTOR = predictor

    app.model = MODEL
    app.idx_to_label = idx_to_label
    app.predictor = predictor
    app.config["IDX_TO_LABEL"] = idx_to_label

    print("Model, predictor & class indices loaded successfully")

    # =========================
    # REGISTER BLUEPRINT
    # =========================
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(transliterasi_bp)
    app.register_blueprint(cara_penggunaan_bp)
    app.register_blueprint(feedback_bp)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
