import json
import os
from datetime import datetime, timezone
from flask import Blueprint, jsonify, request

feedback_bp = Blueprint("feedback", __name__)

FEEDBACK_FILE = os.path.join("data", "feedback.jsonl")


@feedback_bp.route("/api/feedback", methods=["POST"])
def submit_feedback():
    payload = request.get_json(silent=True) or {}
    category = str(payload.get("category", "Saran Fitur")).strip()[:60] or "Saran Fitur"
    author = str(payload.get("author", "")).strip()[:80]
    aksara_note = str(payload.get("aksara_note", "")).strip()[:120]
    message = str(payload.get("message", "")).strip()[:1000]
    page_url = str(payload.get("page_url", "")).strip()[:200]

    if not message or len(message) < 3:
        return jsonify({
            "success": False,
            "error": "Mohon tulis kritik, saran, atau detail kesalahan minimal 3 karakter.",
        }), 400

    os.makedirs(os.path.dirname(FEEDBACK_FILE), exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "category": category,
        "author": author or "Anonim",
        "aksara_note": aksara_note,
        "message": message,
        "page_url": page_url,
    }
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return jsonify({
        "success": True,
        "message": "Matur suksma! Kritik & saran Anda telah tersimpan.",
    })
