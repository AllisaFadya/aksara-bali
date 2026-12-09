from flask import Blueprint, render_template
from utils.balinese_script import AKSARA_INFO

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
def dashboard():
    wianjana = []
    pengangge_suara = []
    pengangge_tengenan = []

    for label, info in AKSARA_INFO.items():
        item = {
            "label": label,
            "short": info.get("short", label),
            "unicode": info["unicode"],
            "latin": info["latin"],
            "category": info["category"],
        }
        if info["category"] == "Wianjana":
            wianjana.append(item)
        elif info["category"] == "Pengangge Suara":
            pengangge_suara.append(item)
        else:
            pengangge_tengenan.append(item)

    return render_template(
        "dashboard.html",
        wianjana=wianjana,
        pengangge_suara=pengangge_suara,
        pengangge_tengenan=pengangge_tengenan,
    )
