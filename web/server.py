import logging
import os
import threading
import numpy as np
import sounddevice as sd
from flask import Flask, jsonify, request, send_file

logging.getLogger("werkzeug").setLevel(logging.ERROR)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Перехват громкости микрофона для живого шарика .ai-decor0
current_volume = 0.0
_orig_input_stream = sd.InputStream

class _VolumeTrackingStream(_orig_input_stream):
    def read(self, frames):
        global current_volume
        chunk, overflowed = super().read(frames)
        rms = float(np.sqrt(np.mean(chunk.flatten() ** 2)))
        current_volume = min(rms * 3.0, 0.35)
        return chunk, overflowed

sd.InputStream = _VolumeTrackingStream


def start_web_server(assistant_app, port: int = 8080) -> None:
    app = Flask(__name__)

    @app.route("/")
    def index():
        return send_file(os.path.join(BASE_DIR, "index.html"))

    @app.route("/style.css")
    def css():
        return send_file(os.path.join(BASE_DIR, "style.css"))

    @app.route("/api/state")
    def get_state():
        data = assistant_app.get_ui_state()
        data["volume"] = current_volume
        return jsonify(data)

    @app.route("/api/command", methods=["POST"])
    def send_command():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        if text:
            assistant_app.execute_text_command(text)
        return jsonify({"ok": True})

    @app.route("/api/log.csv")
    def download_log():
        if os.path.exists(assistant_app.log_path):
            return send_file(
                os.path.abspath(assistant_app.log_path),
                mimetype="text/csv",
                as_attachment=True,
                download_name="log.csv",
            )
        return jsonify({"error": "log not found"}), 404

    threading.Thread(
        target=lambda: app.run(host="127.0.0.1", port=port, use_reloader=False),
        daemon=True,
    ).start()
