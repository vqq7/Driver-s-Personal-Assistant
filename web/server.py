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

    @app.route("/my-orders")
    def my_orders_page():
        return send_file(os.path.join(BASE_DIR, "my_orders.html"))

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

    @app.route("/api/order/select", methods=["POST"])
    def select_order():
        payload = request.get_json(silent=True) or {}
        try:
            oid = int(payload.get("order_id"))
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid order_id"}), 400
        ok = assistant_app.select_order_by_id(oid)
        return jsonify({"ok": ok, "active_order_id": assistant_app.ctx.active_order_id})

    @app.route("/api/my-orders/<int:order_id>/complete", methods=["POST"])
    def complete_my_order(order_id: int):
        ok, msg = assistant_app.complete_my_order(order_id)
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/my-orders/<int:order_id>/cancel", methods=["POST"])
    def cancel_my_order(order_id: int):
        ok, msg = assistant_app.cancel_my_order(order_id)
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/my-orders/<int:order_id>/activate", methods=["POST"])
    def activate_my_order(order_id: int):
        ok, msg = assistant_app.activate_my_order(order_id)
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/my-orders/<int:order_id>/bid", methods=["POST"])
    def update_my_order_bid(order_id: int):
        payload = request.get_json(silent=True) or {}
        try:
            new_bid = int(payload.get("bid"))
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid bid"}), 400
        ok, msg = assistant_app.update_my_order_bid(order_id, new_bid)
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/my-orders/complete-all", methods=["POST"])
    def complete_all_orders():
        ok, msg = assistant_app.complete_all_my_orders()
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/passenger/call", methods=["POST"])
    def call_passenger():
        payload = request.get_json(silent=True) or {}
        raw_oid = payload.get("order_id")
        try:
            oid = int(raw_oid) if raw_oid not in (None, "") else None
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid order_id"}), 400
        ok, msg = assistant_app.call_passenger(order_id=oid)
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/passenger/hangup", methods=["POST"])
    def hangup_passenger():
        ok, msg = assistant_app.end_passenger_call()
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/passenger/message", methods=["POST"])
    def message_passenger():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        raw_oid = payload.get("order_id")
        try:
            oid = int(raw_oid) if raw_oid not in (None, "") else None
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid order_id"}), 400
        if not text:
            return jsonify({"ok": False, "error": "empty text"}), 400
        ok, msg = assistant_app.message_passenger(text=text, order_id=oid)
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/sessions")
    def get_sessions():
        q = str(request.args.get("q", "")).strip()
        try:
            limit = int(request.args.get("limit", 100))
        except (TypeError, ValueError):
            limit = 100
        return jsonify(assistant_app.list_available_sessions(query=q, limit=min(max(1, limit), 500)))

    @app.route("/api/session/select", methods=["POST"])
    def select_session():
        payload = request.get_json(silent=True) or {}
        raw_sid = payload.get("shift_id")
        raw_did = payload.get("driver_id")
        try:
            sid = int(raw_sid) if raw_sid not in (None, "") else None
            did = int(raw_did) if raw_did not in (None, "") else None
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid id"}), 400
        ok = assistant_app.select_session(shift_id=sid, driver_id=did)
        return jsonify({"ok": ok, "selected_shift_id": assistant_app.ctx.selected_shift_id})

    @app.route("/api/session/restart", methods=["POST"])
    def restart_session():
        ok = assistant_app.restart_current_session()
        return jsonify({"ok": ok})

    @app.route("/api/load", methods=["POST"])
    def load_folder():
        payload = request.get_json(silent=True) or {}
        folder = str(payload.get("data_dir", "")).strip()
        if not folder:
            return jsonify({"ok": False, "error": "empty path"}), 400
        ok = assistant_app.reload_data_dir(folder)
        return jsonify({"ok": ok, "data_dir": assistant_app.data_dir})

    @app.route("/api/pause", methods=["POST"])
    def toggle_pause():
        if not assistant_app.allow_sim_controls:
            return jsonify({"ok": False, "error": "locked in 1:1 demo mode", "paused": False}), 403
        payload = request.get_json(silent=True) or {}
        target = bool(payload.get("paused", not assistant_app.paused))
        assistant_app.set_paused(target)
        return jsonify({"ok": True, "paused": assistant_app.paused})

    @app.route("/api/speed", methods=["POST"])
    def set_speed():
        if not assistant_app.allow_sim_controls:
            return jsonify({"ok": False, "error": "locked in 1:1 demo mode", "speed": 1.0}), 403
        payload = request.get_json(silent=True) or {}
        try:
            assistant_app.set_speed(float(payload.get("speed", 1.0)))
            return jsonify({"ok": True, "speed": assistant_app.playback_speed})
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid speed"}), 400

    @app.route("/api/log.csv")
    def download_log():
        if os.path.exists(assistant_app.log_path):
            return send_file(
                os.path.abspath(assistant_app.log_path),
                mimetype="text/csv",
                as_attachment=True,
                download_name=os.path.basename(assistant_app.log_path),
            )
        return jsonify({"error": "log not found"}), 404

    threading.Thread(
        target=lambda: app.run(host="127.0.0.1", port=port, use_reloader=False),
        daemon=True,
    ).start()
