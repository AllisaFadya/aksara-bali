import os
import time
import cv2
import numpy as np
from flask import Blueprint, render_template, request, current_app, jsonify, Response
from werkzeug.utils import secure_filename

transliterasi_bp = Blueprint("transliterasi", __name__)


def _get_predictor():
    predictor = getattr(current_app, "predictor", None)
    if predictor is None:
        import app as app_module

        predictor = getattr(app_module, "PREDICTOR", None)
    if predictor is None:
        raise RuntimeError("Predictor belum dimuat. Periksa app.py")
    return predictor


def _build_synthetic_word_image(word_key: str) -> np.ndarray:
    """Create a clean white-background multi-aksara sample image from static/uploads."""
    recipes = {
        "rama": [("Ra.jpg", None), ("Ma.jpg", None)],
        "kala": [("Ka.jpg", None), ("La.jpg", None)],
        "bali": [("Ba1.jpg", None), ("La.jpg", "ulu")],
        "ramakala": [("Ra.jpg", None), ("Ma.jpg", None), ("SPACE", None), ("Ka.jpg", None), ("La.jpg", None)],
    }
    seq = recipes.get(word_key, recipes["rama"])
    upload_dir = current_app.config["UPLOAD_FOLDER"]

    tiles = []
    for fname, diacritic in seq:
        if fname == "SPACE":
            tiles.append(np.full((380, 180, 3), 255, dtype=np.uint8))
            continue

        path = os.path.join(upload_dir, fname)
        if not os.path.exists(path):
            continue

        im = cv2.imread(path)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        bg = cv2.medianBlur(gray, 51)
        norm = np.clip((gray.astype(np.float32) / (bg.astype(np.float32) + 1.0)) * 255.0, 0, 255).astype(np.uint8)
        _, th = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ys, xs = np.where(th > 0)
        if len(xs) == 0:
            continue
        crop = norm[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        # Clean bright paper to pure white
        crop = np.where(crop > 175, 255, crop).astype(np.uint8)

        # Resize proportionally to fit target glyph height ~170px
        gh, gw = crop.shape
        scale = 165.0 / max(gh, 1)
        nw = max(40, int(gw * scale))
        nh = max(40, int(gh * scale))
        resized = cv2.resize(crop, (nw, nh))

        tile_w = nw + 48
        tile = np.full((380, tile_w), 255, dtype=np.uint8)
        y_off = 160
        tile[y_off : y_off + nh, 24 : 24 + nw] = resized

        if diacritic == "ulu":
            cx = tile_w // 2
            cv2.circle(tile, (cx, 95), 24, 25, 8)

        tiles.append(cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR))

    if not tiles:
        return np.full((380, 600, 3), 255, dtype=np.uint8)

    margin = np.full((380, 50, 3), 255, dtype=np.uint8)
    return np.hstack([margin] + tiles + [margin])


@transliterasi_bp.route("/transliterasi", methods=["GET", "POST"])
def transliterasi():
    image_path = None
    result = None
    error = None
    mode = request.form.get("mode", "auto")

    if request.method == "POST":
        file = request.files.get("image")
        if file and file.filename != "":
            filename = secure_filename(file.filename)
            name, ext = os.path.splitext(filename)
            unique_name = f"{name}_{int(time.time())}{ext or '.jpg'}"
            save_path = os.path.join(current_app.config["UPLOAD_FOLDER"], unique_name)
            file.save(save_path)
            image_path = unique_name

            try:
                predictor = _get_predictor()
                result = predictor.predict(save_path, mode=mode, fast=False)
            except Exception as exc:
                error = f"Gagal memproses gambar: {exc}"

    return render_template(
        "transliterasi.html",
        active_tab="upload",
        image_path=image_path,
        result=result,
        mode=mode,
        error=error,
    )


@transliterasi_bp.route("/kamera", methods=["GET"])
def kamera():
    return render_template(
        "transliterasi.html",
        active_tab="camera",
        image_path=None,
        result=None,
        mode="auto",
        error=None,
    )


@transliterasi_bp.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        predictor = _get_predictor()
        mode = "auto"
        fast = False
        source = None

        if request.content_type and "application/json" in request.content_type:
            payload = request.get_json(silent=True) or {}
            mode = payload.get("mode", "auto")
            fast = bool(payload.get("fast", False))
            source = payload.get("image_base64")
            if not source:
                return jsonify({"success": False, "error": "Data gambar kosong."}), 400
        else:
            mode = request.form.get("mode", "auto")
            fast = request.form.get("fast", "false").lower() == "true"
            file = request.files.get("image")
            if file and file.filename != "":
                source = file.read()
            elif request.form.get("image_base64"):
                source = request.form.get("image_base64")
            else:
                return jsonify({"success": False, "error": "File gambar tidak ditemukan."}), 400

        res = predictor.predict(
            source,
            mode=mode,
            fast=fast,
            include_annotated=True,
            include_crops=True,
        )
        return jsonify(res)
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@transliterasi_bp.route("/api/predict_frame", methods=["POST"])
def api_predict_frame():
    """Low-latency endpoint for Google Translate style live camera AR overlay."""
    try:
        predictor = _get_predictor()
        payload = request.get_json(silent=True) or {}
        image_b64 = payload.get("image_base64")
        if not image_b64:
            return jsonify({"success": False, "error": "Frame kosong."}), 400

        mode = payload.get("mode", "auto")
        res = predictor.predict(
            image_b64,
            mode=mode,
            fast=True,
            include_annotated=False,
            include_crops=False,
        )
        return jsonify(res)
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 500


@transliterasi_bp.route("/api/sample_word/<word_key>", methods=["GET"])
def api_sample_word(word_key):
    """Serve a synthetic multi-aksara sample image for testing connected words."""
    img = _build_synthetic_word_image(word_key)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return jsonify({"success": False, "error": "Gagal membuat contoh gambar."}), 500
    return Response(buf.tobytes(), mimetype="image/jpeg")
