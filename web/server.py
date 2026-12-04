import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from flask import Flask, g, jsonify, request, send_file

def _extract_client_id() -> tuple[str, bool]:
    if hasattr(g, "_client_id"):
        return g._client_id, g._client_id_is_new
    raw = (
        request.headers.get("X-Session-Id")
        or request.args.get("sid")
        or request.cookies.get("drivee_sid")
        or ""
    )
    clean = re.sub(r"[^a-zA-Z0-9_-]", "", str(raw))[:32]
    if len(clean) >= 6:
        g._client_id, g._client_id_is_new = clean, False
    else:
        g._client_id, g._client_id_is_new = uuid.uuid4().hex[:16], True
    return g._client_id, g._client_id_is_new
logging.getLogger("werkzeug").setLevel(logging.ERROR)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Ленивый перехват микрофона — только если используется локальный режим с sounddevice
current_volume = 0.0
_mic_hooked = False


def _enable_local_mic_volume_hook() -> None:
    global _mic_hooked
    if _mic_hooked:
        return
    try:
        import numpy as np
        import sounddevice as sd

        _orig_input_stream = sd.InputStream

        class _VolumeTrackingStream(_orig_input_stream):
            def read(self, frames):
                global current_volume
                chunk, overflowed = super().read(frames)
                rms = float(np.sqrt(np.mean(chunk.flatten() ** 2)))
                current_volume = min(rms * 3.0, 0.35)
                return chunk, overflowed

        sd.InputStream = _VolumeTrackingStream
        _mic_hooked = True
    except Exception:
        pass


class WebSpeechTTS:
    """
    Лёгкий TTS для мобильных клиентов: не озвучивает ничего на ноутбуке,
    а складывает реплики в очередь событий, которую проговаривает браузер телефона.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._events: List[Dict[str, Any]] = []

    @property
    def is_speaking(self) -> bool:
        return False

    def stop(self) -> None:
        with self._lock:
            self._events.clear()

    def speak(self, text: str, allow_audio: bool = True, interrupt: bool = True) -> str:
        clean = " ".join(str(text or "").split())
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        if not clean or not allow_audio:
            return now_ts
        with self._lock:
            self._seq += 1
            self._events.append({
                "seq": self._seq,
                "text": clean,
                "interrupt": bool(interrupt),
                "ts": now_ts,
            })
            if len(self._events) > 30:
                self._events = self._events[-30:]
        return now_ts

    @property
    def current_seq(self) -> int:
        with self._lock:
            return self._seq

    def get_events(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._events)


class MultiUserSessionManager:
    """Управляет изолированными сессиями судей с общей read-only базой CSV."""

    def __init__(
        self,
        data_dir: str,
        shift_id: Optional[int] = None,
        driver_id: Optional[int] = None,
        playback_speed: float = 1.0,
        max_event_gap_sec: float = 4.0,
        demand_path: Optional[str] = None,
        distances_path: Optional[str] = None,
        max_sessions: int = 40,
        idle_ttl_sec: float = 1200.0,
        logs_dir: str = "logs/web_sessions",
    ) -> None:
        from services.session_store import ShiftSessionStore

        self.data_dir = data_dir
        self.default_shift_id = shift_id
        self.default_driver_id = driver_id
        self.playback_speed = playback_speed
        self.max_event_gap_sec = max_event_gap_sec
        self.max_sessions = max_sessions
        self.idle_ttl_sec = idle_ttl_sec
        self.logs_dir = logs_dir
        os.makedirs(self.logs_dir, exist_ok=True)

        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}

        # Загружаем CSV-данные в память один раз на всех пользователей
        self.shared_store = ShiftSessionStore(data_dir)
        zd_file = self._resolve_aux_csv(data_dir, "zone_demand.csv", demand_path)
        dist_file = self._resolve_aux_csv(data_dir, "zone_distances.csv", distances_path)
        self.shared_zd_df = pd.read_csv(zd_file, low_memory=False) if zd_file else None
        self.shared_dist_df = pd.read_csv(dist_file, low_memory=False) if dist_file else None

        threading.Thread(target=self._cleanup_loop, daemon=True).start()

    @staticmethod
    def _resolve_aux_csv(data_dir: str, filename: str, explicit_path: Optional[str]) -> Optional[str]:
        if explicit_path and os.path.exists(explicit_path):
            return explicit_path
        local_path = os.path.join(data_dir, filename)
        if os.path.exists(local_path):
            return local_path
        parent_path = os.path.join(os.path.dirname(os.path.abspath(data_dir)), filename)
        if os.path.exists(parent_path):
            return parent_path
        return None

    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _stop_session_entry(self, entry: Dict[str, Any]) -> None:
        app_inst = entry["app"]
        app_inst.stop_event.set()
        app_inst._restart_event.set()
        log_path = getattr(app_inst, "log_path", None)
        if log_path and os.path.exists(log_path):
            try:
                os.remove(log_path)
            except OSError:
                pass

    def _evict_oldest_locked(self) -> None:
        if not self._sessions:
            return
        oldest_sid = min(self._sessions.keys(), key=lambda k: self._sessions[k]["last_seen"])
        entry = self._sessions.pop(oldest_sid, None)
        if entry:
            self._stop_session_entry(entry)

    def _cleanup_loop(self) -> None:
        while True:
            time.sleep(30.0)
            now = time.monotonic()
            expired: List[Dict[str, Any]] = []
            with self._lock:
                for sid, entry in list(self._sessions.items()):
                    if now - entry["last_seen"] > self.idle_ttl_sec:
                        expired.append(self._sessions.pop(sid))
            for entry in expired:
                self._stop_session_entry(entry)

    def get_or_create(self, client_id: str):
        from app.simulator import DriveeAssistantApp

        now = time.monotonic()
        with self._lock:
            entry = self._sessions.get(client_id)
            if entry is not None:
                entry["last_seen"] = now
                return entry["app"]

            if len(self._sessions) >= self.max_sessions:
                self._evict_oldest_locked()

            safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", client_id)[:32] or uuid.uuid4().hex[:12]
            log_path = os.path.join(self.logs_dir, f"session_{safe_id}.csv")
            web_tts = WebSpeechTTS()
            app_inst = DriveeAssistantApp(
                data_dir=self.data_dir,
                log_path=log_path,
                playback_speed=self.playback_speed,
                use_wake_word=False,
                web_port=0,
                max_event_gap_sec=self.max_event_gap_sec,
                shift_id=self.default_shift_id,
                driver_id=self.default_driver_id,
                allow_sim_controls=True,
                init_stt=False,
                tts_override=web_tts,
                shared_store=self.shared_store,
                shared_zd_df=self.shared_zd_df,
                shared_dist_df=self.shared_dist_df,
            )
            app_inst._push_event_log({
                "ts": app_inst.ctx.sim_ts_str(),
                "speaker": "assistant",
                "text": "Здравствуйте! Я ваш ИИ-помощник Drivee.",
                "action": "info",
                "order_id": None,
                "bid": None,
                "latency_ms": None,
            })
            app_inst._ensure_playback_thread()
            self._sessions[client_id] = {"app": app_inst, "last_seen": now}
            print(f"[Web Demo] Новая сессия {safe_id} (активных пользователей: {len(self._sessions)})")
            return app_inst


def create_flask_app(
    single_assistant_app=None,
    session_manager: Optional[MultiUserSessionManager] = None,
    public_demo_mode: bool = False,
) -> Flask:
    app = Flask(__name__)

    def get_app():
        if session_manager is not None:
            cid, _ = _extract_client_id()
            return session_manager.get_or_create(cid), cid
        return single_assistant_app, "local"

    @app.after_request
    def add_headers(response):
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        if session_manager is not None:
            cid, is_new = _extract_client_id()
            if is_new or request.cookies.get("drivee_sid") != cid:
                response.set_cookie("drivee_sid", cid, max_age=86400, samesite="Lax")
        return response

    @app.route("/")
    def index():
        return send_file(os.path.join(BASE_DIR, "index.html"))

    @app.route("/my-orders")
    def my_orders_page():
        return send_file(os.path.join(BASE_DIR, "my_orders.html"))

    @app.route("/style.css")
    def css():
        return send_file(os.path.join(BASE_DIR, "style.css"))

    @app.route("/api/health")
    def health():
        return jsonify({
            "ok": True,
            "multi_user": session_manager is not None,
            "active_users": session_manager.active_count() if session_manager else 1,
        })

    @app.route("/api/state")
    def get_state():
        assistant_app, cid = get_app()
        data = assistant_app.get_ui_state()
        data["volume"] = 0.0 if session_manager is not None else current_volume
        data["public_demo_mode"] = public_demo_mode
        data["client_id"] = cid
        if isinstance(assistant_app.tts, WebSpeechTTS):
            data["speech_events"] = assistant_app.tts.get_events()
            data["speech_seq"] = assistant_app.tts.current_seq
        else:
            data["speech_events"] = []
            data["speech_seq"] = 0
        return jsonify(data)

    @app.route("/api/command", methods=["POST"])
    def send_command():
        assistant_app, _ = get_app()
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        recognized = False
        if text:
            recognized = bool(assistant_app.execute_text_command(text))
        return jsonify({"ok": True, "recognized": recognized})

    @app.route("/api/order/select", methods=["POST"])
    def select_order():
        assistant_app, _ = get_app()
        payload = request.get_json(silent=True) or {}
        try:
            oid = int(payload.get("order_id"))
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid order_id"}), 400
        ok = assistant_app.select_order_by_id(oid)
        return jsonify({"ok": ok, "active_order_id": assistant_app.ctx.active_order_id})

    @app.route("/api/my-orders/<int:order_id>/complete", methods=["POST"])
    def complete_my_order(order_id: int):
        assistant_app, _ = get_app()
        ok, msg = assistant_app.complete_my_order(order_id)
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/my-orders/<int:order_id>/cancel", methods=["POST"])
    def cancel_my_order(order_id: int):
        assistant_app, _ = get_app()
        ok, msg = assistant_app.cancel_my_order(order_id)
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/my-orders/<int:order_id>/activate", methods=["POST"])
    def activate_my_order(order_id: int):
        assistant_app, _ = get_app()
        ok, msg = assistant_app.activate_my_order(order_id)
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/my-orders/<int:order_id>/bid", methods=["POST"])
    def update_my_order_bid(order_id: int):
        assistant_app, _ = get_app()
        payload = request.get_json(silent=True) or {}
        try:
            new_bid = int(payload.get("bid"))
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid bid"}), 400
        ok, msg = assistant_app.update_my_order_bid(order_id, new_bid)
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/my-orders/complete-all", methods=["POST"])
    def complete_all_orders():
        assistant_app, _ = get_app()
        ok, msg = assistant_app.complete_all_my_orders()
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/passenger/call", methods=["POST"])
    def call_passenger():
        assistant_app, _ = get_app()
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
        assistant_app, _ = get_app()
        ok, msg = assistant_app.end_passenger_call()
        return jsonify({"ok": ok, "message": msg})

    @app.route("/api/passenger/message", methods=["POST"])
    def message_passenger():
        assistant_app, _ = get_app()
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
        assistant_app, _ = get_app()
        q = str(request.args.get("q", "")).strip()
        try:
            limit = int(request.args.get("limit", 100))
        except (TypeError, ValueError):
            limit = 100
        return jsonify(assistant_app.list_available_sessions(query=q, limit=min(max(1, limit), 500)))

    @app.route("/api/session/select", methods=["POST"])
    def select_session():
        assistant_app, _ = get_app()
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
        assistant_app, _ = get_app()
        ok = assistant_app.restart_current_session()
        return jsonify({"ok": ok})

    @app.route("/api/load", methods=["POST"])
    def load_folder():
        if public_demo_mode:
            return jsonify({"ok": False, "error": "disabled in public demo mode"}), 403
        assistant_app, _ = get_app()
        payload = request.get_json(silent=True) or {}
        folder = str(payload.get("data_dir", "")).strip()
        if not folder:
            return jsonify({"ok": False, "error": "empty path"}), 400
        ok = assistant_app.reload_data_dir(folder)
        return jsonify({"ok": ok, "data_dir": assistant_app.data_dir})

    @app.route("/api/pause", methods=["POST"])
    def toggle_pause():
        assistant_app, _ = get_app()
        if not assistant_app.allow_sim_controls:
            return jsonify({"ok": False, "error": "locked in 1:1 demo mode", "paused": False}), 403
        payload = request.get_json(silent=True) or {}
        target = bool(payload.get("paused", not assistant_app.paused))
        assistant_app.set_paused(target)
        return jsonify({"ok": True, "paused": assistant_app.paused})

    @app.route("/api/speed", methods=["POST"])
    def set_speed():
        assistant_app, _ = get_app()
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
        assistant_app, _ = get_app()
        if os.path.exists(assistant_app.log_path):
            return send_file(
                os.path.abspath(assistant_app.log_path),
                mimetype="text/csv",
                as_attachment=True,
                download_name="drivee_session_log.csv",
            )
        return jsonify({"error": "log not found"}), 404

    return app


def start_web_server(assistant_app, port: int = 8080) -> None:
    """Локальный однопользовательский режим (для main.py)."""
    _enable_local_mic_volume_hook()
    flask_app = create_flask_app(single_assistant_app=assistant_app, public_demo_mode=False)
    threading.Thread(
        target=lambda: flask_app.run(host="127.0.0.1", port=port, use_reloader=False, threaded=True),
        daemon=True,
    ).start()


def run_multiuser_web_server(
    data_dir: str,
    port: int = 8080,
    host: str = "0.0.0.0",
    shift_id: Optional[int] = None,
    driver_id: Optional[int] = None,
    playback_speed: float = 1.0,
    max_event_gap_sec: float = 4.0,
    demand_path: Optional[str] = None,
    distances_path: Optional[str] = None,
    max_sessions: int = 40,
) -> None:
    """Многопользовательский режим для телефонов судей через ngrok."""
    manager = MultiUserSessionManager(
        data_dir=data_dir,
        shift_id=shift_id,
        driver_id=driver_id,
        playback_speed=playback_speed,
        max_event_gap_sec=max_event_gap_sec,
        demand_path=demand_path,
        distances_path=distances_path,
        max_sessions=max_sessions,
    )
    flask_app = create_flask_app(session_manager=manager, public_demo_mode=True)
    flask_app.run(host=host, port=port, use_reloader=False, threaded=True)