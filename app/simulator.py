import os
import threading
import time
import webbrowser
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app.command_handler import VoiceCommandHandler
from engine.decision import DecisionEngine, _norm_zone, _safe_float
from models import DriverCommand, OrderDecision, ShiftContext, ValidationRules
from services.csv_logger import ShiftCsvLogger
from services.session_store import ShiftSessionStore
from services.tts import FastLocalTTS
#from stt.listener import ContinuousVoiceAssistant


class DriveeAssistantApp:
    # Время жизни смарт-уведомления на экране водителя (сек)
    SMART_NOTIF_TTL_SEC = 15.0
    # 0.0 = строго 1:1 реальное время без сжатия пауз (требование полуфинала)
    DEFAULT_MAX_EVENT_GAP_SEC = 0.0
    SPEED_STEPS = [0.5, 1.0, 2.0, 5.0, 10.0]

    def __init__(
        self,
        data_dir: str,
        log_path: str = "log.csv",
        playback_speed: float = 1.0,
        use_wake_word: bool = False,
        web_port: int = 8080,
        demand_path: Optional[str] = None,
        distances_path: Optional[str] = None,
        max_event_gap_sec: float = DEFAULT_MAX_EVENT_GAP_SEC,
        excel_bom: bool = False,
        shift_id: Optional[int] = None,
        driver_id: Optional[int] = None,
        allow_sim_controls: bool = False,
        init_stt: bool = True,
        tts_override: Optional[Any] = None,
        shared_store: Optional[ShiftSessionStore] = None,
        shared_zd_df: Optional[pd.DataFrame] = None,
        shared_dist_df: Optional[pd.DataFrame] = None,
    ):
        self.data_dir = data_dir
        self.log_path = log_path
        self.allow_sim_controls = bool(allow_sim_controls)
        self.playback_speed = max(playback_speed, 0.1) if self.allow_sim_controls else 1.0
        self.web_port = web_port
        self.demand_path = demand_path
        self.distances_path = distances_path
        self.max_event_gap_sec = max(0.0, float(max_event_gap_sec)) if self.allow_sim_controls else 0.0
        self.excel_bom = excel_bom
        self.paused = False

        self._lock = threading.Lock()
        self.stop_event = threading.Event()
        self._restart_event = threading.Event()
        self._playback_thread: Optional[threading.Thread] = None

        self.tts = tts_override if tts_override is not None else FastLocalTTS(rate=215)
        self.logger = ShiftCsvLogger(log_path=log_path, excel_bom=excel_bom)
        self.session_store: Optional[ShiftSessionStore] = shared_store
        self.zd_df = shared_zd_df
        self.dist_df = shared_dist_df
        self.current_session_meta: Optional[Dict[str, Any]] = None

        self._load_shift_data(
            data_dir,
            shift_id=shift_id,
            driver_id=driver_id,
            reuse_store=(shared_store is not None),
        )

        rules = self._validation_rules
        self.stt = None
        if init_stt:
            from stt.listener import ContinuousVoiceAssistant
            self.stt = ContinuousVoiceAssistant(
                model_name="v2_ctc",
                use_wake_word=use_wake_word,
                wake_similarity=75.0,
                cmd_similarity=75.0,
                rules=rules,
                tts_ref=self.tts,
                allow_sim_controls=self.allow_sim_controls,
            )

    def _build_validation_rules(self) -> ValidationRules:
        collected: set = set()
        if self.zd_df is not None and "zone" in self.zd_df.columns:
            collected.update(pd.to_numeric(self.zd_df["zone"], errors="coerce").dropna().astype(int).unique().tolist())
        if self.dist_df is not None:
            for col in ("zone_a", "zone_b"):
                if col in self.dist_df.columns:
                    collected.update(pd.to_numeric(self.dist_df[col], errors="coerce").dropna().astype(int).unique().tolist())
        for order in self.orders_map.values():
            for col in ("from_zone", "to_zone"):
                z = _norm_zone(order.get(col))
                if z.isdigit():
                    collected.add(int(z))

        known_zones = collected if len(collected) >= 5 else None
        max_zone_id = max(100, max(collected)) if collected else 100
        return ValidationRules(
            min_bid_rub=50,
            max_bid_rub=50_000,
            min_pickup_km=0.2,
            max_pickup_km=30.0,
            min_zone_id=1,
            max_zone_id=max_zone_id,
            valid_zones=known_zones,
        )

    def _resolve_aux_csv(self, data_dir: str, filename: str, explicit_path: Optional[str]) -> Optional[str]:
        if explicit_path and os.path.exists(explicit_path):
            return explicit_path
        local_path = os.path.join(data_dir, filename)
        if os.path.exists(local_path):
            return local_path
        parent_path = os.path.join(os.path.dirname(os.path.abspath(data_dir)), filename)
        if os.path.exists(parent_path):
            return parent_path
        return None

    def _handle_sim_voice_control(self, action: str) -> str:
        """Выполняет голосовые команды управления симулятором (только при allow_sim_controls=True)."""
        if not self.allow_sim_controls:
            return "Управление лентой отключено в режиме демо"
        if action == "pause":
            self.paused = True
            self.ctx.set_clock_anchor(self.ctx.live_sim_ts(), speed=self.playback_speed, paused=True)
            return "Лента на паузе"
        if action == "resume":
            self.paused = False
            self.ctx.set_clock_anchor(self.ctx.current_sim_ts, speed=self.playback_speed, paused=False)
            return "Лента продолжена"
        if action == "speed_up":
            nxt = next((s for s in self.SPEED_STEPS if s > self.playback_speed + 0.01), self.SPEED_STEPS[-1])
            self.playback_speed = nxt
            self.ctx.set_clock_anchor(self.ctx.live_sim_ts(), speed=self.playback_speed, paused=self.paused)
            return f"Скорость {nxt:g}x"
        if action == "speed_down":
            prev = next((s for s in reversed(self.SPEED_STEPS) if s < self.playback_speed - 0.01), self.SPEED_STEPS[0])
            self.playback_speed = prev
            self.ctx.set_clock_anchor(self.ctx.live_sim_ts(), speed=self.playback_speed, paused=self.paused)
            return f"Скорость {prev:g}x"
        if action == "restart":
            self.paused = False
            self._restart_event.set()
            return "Перезапускаю смену"
        return "Готово"

    def _load_shift_data(
        self,
        data_dir: str,
        shift_id: Optional[int] = None,
        driver_id: Optional[int] = None,
        reuse_store: bool = False,
    ) -> None:
        self.data_dir = data_dir
        if not reuse_store or self.session_store is None or os.path.abspath(self.session_store.data_dir) != os.path.abspath(data_dir):
            self.session_store = ShiftSessionStore(data_dir)
            zd_file = self._resolve_aux_csv(data_dir, "zone_demand.csv", self.demand_path)
            dist_file = self._resolve_aux_csv(data_dir, "zone_distances.csv", self.distances_path)
            self.zd_df = pd.read_csv(zd_file, low_memory=False) if zd_file else None
            self.dist_df = pd.read_csv(dist_file, low_memory=False) if dist_file else None

        self.feed_df, self.notif_df, self.orders_map, meta = self.session_store.load_session(
            shift_id=shift_id,
            driver_id=driver_id,
        )
        self.current_session_meta = meta

        start_ts = self._detect_start_ts()
        sel_sid = meta["shift_id"] if meta else shift_id
        sel_did = meta.get("driver_id") if meta else driver_id
        self.ctx = ShiftContext(
            shift_start_ts=start_ts,
            current_sim_ts=start_ts,
            selected_shift_id=sel_sid,
            selected_driver_id=sel_did,
        )
        self.engine = DecisionEngine(zone_demand_df=self.zd_df, zone_distances_df=self.dist_df)
        self.cmd_handler = VoiceCommandHandler(
            engine=self.engine,
            orders_map=self.orders_map,
            ctx=self.ctx,
            tts=self.tts,
            logger=self.logger,
            sim_control=(self._handle_sim_voice_control if self.allow_sim_controls else None),
        )
        self._validation_rules = self._build_validation_rules()

    def _ensure_playback_thread(self) -> None:
        if self._playback_thread is None or not self._playback_thread.is_alive():
            self._playback_thread = threading.Thread(target=self._run_shift_playback, daemon=True)
            self._playback_thread.start()

    def list_available_sessions(self, query: str = "", limit: int = 100) -> Dict[str, Any]:
        with self._lock:
            sessions = self.session_store.list_sessions(query=query, limit=limit) if self.session_store else []
            total = self.session_store.total_sessions_count() if self.session_store else 0
            return {
                "data_dir": self.data_dir,
                "total": total,
                "selected_shift_id": self.ctx.selected_shift_id,
                "selected_driver_id": self.ctx.selected_driver_id,
                "paused": self.paused,
                "playback_speed": self.playback_speed,
                "allow_sim_controls": self.allow_sim_controls,
                "sessions": sessions,
            }

    def select_session(self, shift_id: Optional[int] = None, driver_id: Optional[int] = None) -> bool:
        with self._lock:
            if self.session_store is None:
                return False
            resolved = self.session_store.resolve_shift_id(shift_id=shift_id, driver_id=driver_id)
            if shift_id is not None and resolved is None:
                return False
            if driver_id is not None and resolved is None:
                return False
            self.paused = False
            if hasattr(self.tts, "stop"):
                self.tts.stop()
            # Пересоздаём log.csv, чтобы в нём всегда был ровно один прогон смены
            self.logger = ShiftCsvLogger(log_path=self.log_path, excel_bom=self.excel_bom)
            self._load_shift_data(self.data_dir, shift_id=resolved, reuse_store=True)
            self._restart_event.set()
            self._ensure_playback_thread()
        return True

    def restart_current_session(self) -> bool:
        return self.select_session(shift_id=self.ctx.selected_shift_id)

    def reload_data_dir(
        self,
        new_data_dir: str,
        shift_id: Optional[int] = None,
        driver_id: Optional[int] = None,
    ) -> bool:
        if not os.path.exists(os.path.join(new_data_dir, "orders.csv")):
            return False
        with self._lock:
            self.paused = False
            if hasattr(self.tts, "stop"):
                self.tts.stop()
            self.logger = ShiftCsvLogger(log_path=self.log_path, excel_bom=self.excel_bom)
            self._load_shift_data(new_data_dir, shift_id=shift_id, driver_id=driver_id, reuse_store=False)
            if self.stt is not None:
                self.stt.rules = self._build_validation_rules()
            self._restart_event.set()
            self._ensure_playback_thread()
        return True

    def select_order_by_id(self, order_id: int) -> bool:
        with self._lock:
            cards = self.cmd_handler.get_ordered_visible_cards()
            card = next((c for c in cards if int(c["order_id"]) == int(order_id)), None)
            if card is None:
                return False
            self.ctx.active_order_id = int(order_id)
            self.ctx.active_order_score = float(card.get("score_hourly", 0.0))
            self.ctx.active_recommended_bid = int(card.get("recommended_bid") or card.get("price", 0))
            return True

    def complete_my_order(self, order_id: int) -> Tuple[bool, str]:
        with self._lock:
            return self.cmd_handler.complete_my_order(order_id=order_id)

    def cancel_my_order(self, order_id: int) -> Tuple[bool, str]:
        with self._lock:
            return self.cmd_handler.cancel_my_order(order_id=order_id)

    def activate_my_order(self, order_id: int) -> Tuple[bool, str]:
        with self._lock:
            return self.cmd_handler.activate_my_order(order_id=order_id)

    def update_my_order_bid(self, order_id: int, new_bid: int) -> Tuple[bool, str]:
        with self._lock:
            return self.cmd_handler.update_my_order_bid(order_id=order_id, new_bid=new_bid)

    def complete_all_my_orders(self) -> Tuple[bool, str]:
        with self._lock:
            return self.cmd_handler.complete_all_my_orders()

    def call_passenger(self, order_id: Optional[int] = None) -> Tuple[bool, str]:
        with self._lock:
            return self.cmd_handler.call_passenger(order_id=order_id)

    def end_passenger_call(self) -> Tuple[bool, str]:
        with self._lock:
            return self.cmd_handler.end_passenger_call()

    def message_passenger(self, text: str, order_id: Optional[int] = None) -> Tuple[bool, str]:
        with self._lock:
            return self.cmd_handler.message_passenger(text=text, order_id=order_id)

    def set_paused(self, paused: bool) -> bool:
        if not self.allow_sim_controls:
            return False
        with self._lock:
            self.paused = bool(paused)
            self.ctx.set_clock_anchor(self.ctx.live_sim_ts(), speed=self.playback_speed, paused=self.paused)
        return True

    def set_speed(self, speed: float) -> bool:
        if not self.allow_sim_controls:
            return False
        with self._lock:
            self.playback_speed = max(0.1, min(20.0, float(speed)))
            self.ctx.set_clock_anchor(self.ctx.live_sim_ts(), speed=self.playback_speed, paused=self.paused)
        return True

    def set_wake_word(self, enabled: bool) -> None:
        with self._lock:
            if self.stt is not None:
                self.stt.set_wake_word_mode(bool(enabled))

    def _detect_start_ts(self) -> pd.Timestamp:
        candidates = []
        if len(self.feed_df) > 0 and "ts" in self.feed_df.columns:
            ts_min = self.feed_df["ts"].dropna().min()
            if pd.notna(ts_min):
                candidates.append(pd.Timestamp(ts_min))
        if len(self.notif_df) > 0 and "sent_ts" in self.notif_df.columns:
            sent_min = self.notif_df["sent_ts"].dropna().min()
            if pd.notna(sent_min):
                candidates.append(pd.Timestamp(sent_min))
        return min(candidates) if candidates else pd.Timestamp.now()

    def _on_voice_command(self, cmd: DriverCommand) -> None:
        with self._lock:
            self.cmd_handler.handle(cmd)

    def execute_text_command(self, text: str) -> bool:
        if self.stt is not None:
            cmd = self.stt.process_text_command(text)
        else:
            import re
            from datetime import datetime
            from stt.matcher import FuzzyMatcher
            from stt.normalizer import RussianNumberNormalizer
            from stt.parser import FuzzyCommandParser
            from stt.templates import FILLER_PREFIXES, WAKE_CANDIDATES

            norm_text = RussianNumberNormalizer.normalize(text)
            if not norm_text:
                return False
            words = re.findall(r"\d+\.\d+|\w+", norm_text.lower())
            idx = 0
            while idx < len(words) and words[idx] in FILLER_PREFIXES:
                idx += 1
            if idx < len(words):
                best_wake = max(FuzzyMatcher.similarity_percent(words[idx], w) for w in WAKE_CANDIDATES)
                if best_wake >= 75.0:
                    idx += 1
            clean_text = " ".join(words[idx:]).strip() or norm_text
            cmd = FuzzyCommandParser.parse(
                clean_text=clean_text,
                raw_text=text.strip(),
                driver_end_ts=datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                stt_latency_ms=0.0,
                min_similarity=75.0,
                rules=getattr(self, "_validation_rules", None) or self._build_validation_rules(),
                allow_sim_controls=self.allow_sim_controls,
            )
        if cmd is not None:
            self._on_voice_command(cmd)
            return cmd.intent != "UNKNOWN"
        return False

    def get_ui_state(self) -> Dict[str, Any]:
        with self._lock:
            st = self.engine.state
            self.cmd_handler.get_ordered_visible_cards()

            clean_notifs = sorted(
                [{k: v for k, v in card.items() if not k.startswith("_")} for card in self.ctx.active_smart_notifs.values()],
                key=lambda c: int(c.get("slot", 9999)),
            )
            clean_feed = sorted(
                [dict(card) for card in self.ctx.feed_cards],
                key=lambda c: int(c.get("slot", 9999)),
            )

            clean_my_orders: List[Dict[str, Any]] = []
            active_my_count = 0
            for idx, mo in enumerate(self.ctx.my_orders, start=1):
                item = {k: v for k, v in mo.items() if not k.startswith("_")}
                item["index"] = idx
                item["remaining_s"] = None
                if mo.get("status") in ("in_progress", "queued"):
                    active_my_count += 1
                clean_my_orders.append(item)

            return {
                "data_dir": self.data_dir,
                "sim_ts": self.ctx.sim_ts_str(),
                "shift_finished": self.ctx.shift_finished,
                "selected_shift_id": self.ctx.selected_shift_id,
                "selected_driver_id": self.ctx.selected_driver_id,
                "session_meta": self.current_session_meta,
                "sessions_count": self.session_store.total_sessions_count() if self.session_store else 0,
                "paused": self.paused,
                "playback_speed": self.playback_speed,
                "allow_sim_controls": self.allow_sim_controls,
                "use_wake_word": bool(getattr(self.stt, "use_wake_word", False)) if self.stt is not None else False,
                "active_order_id": self.ctx.active_order_id,
                "last_announced_order_id": self.ctx.last_announced_order_id,
                "active_recommended_bid": self.ctx.active_recommended_bid,
                "ride_remaining_s": None,
                "shift_summary": self.ctx.shift_summary,
                "active_my_orders_count": active_my_count,
                "my_orders": clean_my_orders,
                "active_call": dict(self.ctx.active_call) if self.ctx.active_call else None,
                "passenger_messages": list(self.ctx.passenger_messages[-30:]),
                "state": {
                    "min_price": st.min_price,
                    "min_hourly": st.min_hourly,
                    "max_pickup_km": st.max_pickup_km,
                    "min_trip_km": st.min_trip_km,
                    "max_trip_km": st.max_trip_km,
                    "min_trip_min": st.min_trip_min,
                    "max_trip_min": st.max_trip_min,
                    "target_zone": st.target_zone,
                    "exclude_outside_city": st.exclude_outside_city,
                    "excluded_zones": sorted(list(st.excluded_zones)),
                    "quiet": st.quiet,
                    "earnings": st.earnings,
                    "expenses": st.expenses,
                    "net_profit": st.earnings - st.expenses,
                    "shift_goal": st.shift_goal,
                    "rides_count": st.rides_count,
                    "current_zone": st.current_zone,
                },
                "feed_cards": clean_feed,
                "smart_notifs": clean_notifs,
                "hidden_orders": list(self.ctx.hidden_orders[-25:]),
                "event_log": list(self.ctx.event_log[-30:]),
            }

    def _push_event_log(self, entry: Dict[str, Any]) -> None:
        self.ctx.event_log.append(entry)
        if len(self.ctx.event_log) > 100:
            self.ctx.event_log.pop(0)

    def _record_hidden_order(self, oid: int, order: dict, pickup_m: float, reason: str, source: str) -> None:
        if any(h["order_id"] == oid and h["reason"] == reason for h in self.ctx.hidden_orders[-15:]):
            return
        pax_num = _safe_float(order.get("passenger_price"))
        self.ctx.hidden_orders.append({
            "ts": self.ctx.sim_ts_str(),
            "order_id": oid,
            "source": source,
            "price": int(round(pax_num)) if pax_num is not None else 0,
            "pickup_km": round(pickup_m / 1000.0, 1),
            "from_zone": _norm_zone(order.get("from_zone", "")),
            "to_zone": _norm_zone(order.get("to_zone", "")),
            "reason": reason,
        })
        if len(self.ctx.hidden_orders) > 60:
            self.ctx.hidden_orders.pop(0)

    def _track_best_missed(self, card: Dict[str, Any]) -> None:
        oid = int(card["order_id"])
        if not card.get("profitable") or oid in self.engine.state.taken_orders:
            return
        score = float(card.get("score_hourly", 0.0))
        cur = self.ctx.best_missed_order
        if cur is None or score > float(cur.get("score_hourly", 0.0)):
            self.ctx.best_missed_order = {
                "order_id": oid,
                "price": int(card.get("price", 0)),
                "score_hourly": round(score),
                "to_zone": card.get("to_zone", ""),
            }

    def _speak_info_hint(self, text: str, desc: str = "", force_audio: bool = False) -> None:
        allow_audio = force_audio or (not self.engine.state.quiet)
        if not allow_audio:
            return
        sim_ts = self.ctx.sim_ts_str()
        real_ts = self.tts.speak(text, allow_audio=True, interrupt=False)
        self.logger.log_assistant(sim_ts, text, real_ts, action="info")
        self._push_event_log({
            "ts": sim_ts,
            "speaker": "assistant",
            "text": text,
            "action": "info",
            "order_id": None,
            "bid": None,
            "latency_ms": None,
        })
        print(f"💡 [Подсказка -> info] '{text}' ({desc})")

    def _build_card_and_decision(
        self,
        oid: int,
        pickup_m: float,
        event_ts: pd.Timestamp,
        source: str,
        is_expired: bool = False,
        fallback_price: Optional[float] = None,
    ) -> Optional[Tuple[dict, OrderDecision]]:
        order = self.orders_map.get(oid)
        if not order or oid in self.engine.state.closed_orders:
            return None

        eval_order = order
        if _safe_float(order.get("passenger_price")) is None and fallback_price is not None:
            eval_order = dict(order)
            eval_order["passenger_price"] = fallback_price

        decision = self.engine.evaluate_order(
            order=eval_order,
            straight_pickup_m=pickup_m,
            current_ts=event_ts,
            source=source,
            is_expired=is_expired,
            auto_mark_announced=False,
        )

        pax_num = _safe_float(eval_order.get("passenger_price"))
        pax_price = int(round(pax_num)) if pax_num is not None else 0
        rec_num = _safe_float(eval_order.get("recommended_price"))
        rec_price = int(round(rec_num)) if (rec_num is not None and rec_num > 0) else pax_price
        trip_dist_num = _safe_float(eval_order.get("trip_distance_m"))
        trip_km = round(trip_dist_num / 1000.0, 1) if trip_dist_num is not None else 0.0
        trip_dur_num = _safe_float(eval_order.get("trip_duration_s"))

        card_info = {
            "order_id": oid,
            "source": source,
            "price": pax_price,
            "rec_price": rec_price,
            "pickup_m": float(pickup_m),
            "pickup_km": round(pickup_m / 1000.0, 1),
            "trip_distance_m": float(trip_dist_num or 0.0),
            "trip_km": trip_km,
            "trip_duration_s": float(trip_dur_num or 0.0),
            "from_zone": _norm_zone(eval_order.get("from_zone", "")),
            "to_zone": _norm_zone(eval_order.get("to_zone", "")),
            "profitable": decision.is_profitable,
            "recommended": decision.is_profitable,
            "recommended_bid": decision.recommended_bid,
            "score_hourly": round(decision.score_hourly),
            "reason": decision.reason,
        }

        if decision.is_profitable:
            self._track_best_missed(card_info)
        elif oid not in self.engine.state.announced_orders:
            self._record_hidden_order(oid, eval_order, pickup_m, decision.reason, source)

        return card_info, decision

    def _announce_decision(
        self,
        decision: OrderDecision,
        card_info: Dict[str, Any],
        event_ts: pd.Timestamp,
        prefix_icon: str,
        label: str,
    ) -> bool:
        """
        Озвучивает выгодный заказ и записывает рекомендацию в log.csv.
        Если TTS занят, возвращает False (без пометки announced), чтобы не обрывать фразу
        и озвучить заказ на следующем тике, пока он ещё в ленте/уведомлении.
        """
        if not decision.should_speak or self.engine.state.quiet:
            return False
        if self.tts.is_speaking:
            return False

        oid = decision.order_id
        sim_ts = pd.Timestamp(event_ts).strftime("%Y-%m-%d %H:%M:%S")
        pax_price = int(card_info.get("price", 0))
        # Пишем bid только если ставка реально прозвучала ("ставь N"), иначе пусто
        log_bid: Optional[int] = decision.recommended_bid if (decision.recommended_bid != pax_price) else None

        self.engine.mark_announced(oid, event_ts)
        self.ctx.active_order_id = oid
        self.ctx.active_order_score = decision.score_hourly
        self.ctx.active_recommended_bid = decision.recommended_bid
        self.ctx.last_announced_order_id = oid
        self.ctx.last_announced_card = {k: v for k, v in card_info.items() if not k.startswith("_")}

        print(f"[{sim_ts}] {prefix_icon} {label} #{oid}: {decision.speech_text} ({decision.score_hourly:.0f} ₽/ч)")

        real_ts = self.tts.speak(decision.speech_text, allow_audio=True, interrupt=False)
        self.logger.log_assistant(
            sim_ts=sim_ts,
            text=decision.speech_text,
            real_start_ts=real_ts,
            action=decision.action,
            order_id=oid,
            bid=log_bid,
        )
        self._push_event_log({
            "ts": sim_ts,
            "speaker": "assistant",
            "text": decision.speech_text,
            "action": decision.action,
            "order_id": oid,
            "bid": log_bid,
            "latency_ms": None,
        })
        return True

    def _interruptible_sleep(self, seconds: float) -> bool:
        """Ждёт заданное время с поддержкой паузы (в режиме отладки) и перезапуска."""
        step = 0.1
        remaining = seconds
        while remaining > 0 or (self.allow_sim_controls and self.paused):
            if self.stop_event.is_set() or self._restart_event.is_set():
                return False
            if self.allow_sim_controls and self.paused:
                if self._restart_event.wait(timeout=0.1):
                    return False
                continue
            chunk = min(step, remaining)
            if self._restart_event.wait(timeout=chunk):
                return False
            remaining -= chunk
        return not self.stop_event.is_set()

    def _process_single_event(self, event_ts: pd.Timestamp, ev_type: str, payload: dict) -> None:
        """Обрабатывает одно событие ленты или смарт-уведомления (вызывается под self._lock)."""
        self.ctx.set_clock_anchor(event_ts, speed=self.playback_speed, paused=self.paused)

        dz = _norm_zone(payload.get("driver_zone"))
        if dz:
            self.engine.state.current_zone = dz

        expired_notifs = [
            nid for nid, info in self.ctx.active_smart_notifs.items()
            if (event_ts - info["_sent_ts"]).total_seconds() > self.SMART_NOTIF_TTL_SEC
        ]
        for nid in expired_notifs:
            self.ctx.active_smart_notifs.pop(nid, None)
            if self.ctx.active_order_id == nid:
                self.ctx.active_order_id = None
                self.ctx.active_order_score = 0.0

        if ev_type == "feed":
            raw_ids = str(payload.get("order_ids", "")).strip()
            raw_pickups = str(payload.get("pickup_m", "")).strip()
            if not raw_ids or raw_ids.lower() == "nan":
                self.ctx.visible_feed_orders.clear()
                self.ctx.feed_cards.clear()
                if self.ctx.active_order_id not in self.ctx.active_smart_notifs:
                    self.ctx.active_order_id = None
                    self.ctx.active_order_score = 0.0
                return

            ids = []
            for x in raw_ids.split(";"):
                tok = x.strip()
                if tok and tok.lower() != "nan":
                    num = _safe_float(tok)
                    if num is not None:
                        ids.append(int(num))
            pickups = []
            for x in raw_pickups.split(";"):
                tok = x.strip()
                if tok and tok.lower() != "nan":
                    num = _safe_float(tok)
                    if num is not None:
                        pickups.append(float(num))

            self.ctx.visible_feed_orders = set(ids)

            if (
                self.ctx.active_order_id is not None
                and self.ctx.active_order_id not in self.ctx.visible_feed_orders
                and self.ctx.active_order_id not in self.ctx.active_smart_notifs
            ):
                self.ctx.active_order_id = None
                self.ctx.active_order_score = 0.0

            new_cards: List[dict] = []
            speak_candidates: List[Tuple[OrderDecision, Dict[str, Any], str, str]] = []

            for oid, pickup_m in zip(ids, pickups):
                res = self._build_card_and_decision(oid, pickup_m, event_ts, "feed", is_expired=False)
                if res:
                    card, decision = res
                    new_cards.append(card)
                    if decision.should_speak:
                        speak_candidates.append((decision, card, "📢", "Лента"))

            # Проверяем отложенные активные смарт-уведомления, если TTS освободился
            for nid, ncard in list(self.ctx.active_smart_notifs.items()):
                if nid in self.engine.state.announced_orders or nid in self.engine.state.closed_orders:
                    continue
                pending_dec = ncard.get("_pending_decision")
                if pending_dec is not None and pending_dec.should_speak:
                    speak_candidates.append((pending_dec, ncard, "⚡", "Уведомление"))

            new_cards.sort(key=lambda c: (bool(c["profitable"]), c["score_hourly"]), reverse=True)
            self.ctx.feed_cards = new_cards
            self.cmd_handler.get_ordered_visible_cards()

            if speak_candidates:
                best_dec, best_card, icon, lbl = max(speak_candidates, key=lambda item: item[0].score_hourly)
                if self._announce_decision(best_dec, best_card, event_ts, icon, lbl):
                    best_card.pop("_pending_decision", None)

        elif ev_type == "smartnotif":
            oid_num = _safe_float(payload.get("order_id"))
            pk_num = _safe_float(payload.get("pickup_m"))
            fb_price = _safe_float(payload.get("price"))
            if oid_num is not None and pk_num is not None:
                oid = int(oid_num)
                res = self._build_card_and_decision(
                    oid, pk_num, event_ts, "smartnotif", is_expired=False, fallback_price=fb_price
                )
                if res:
                    card, decision = res
                    card["_sent_ts"] = event_ts
                    if decision.should_speak:
                        card["_pending_decision"] = decision
                    self.ctx.active_smart_notifs[oid] = card
                    self.cmd_handler.get_ordered_visible_cards()
                    if decision.should_speak:
                        if self._announce_decision(decision, card, event_ts, "⚡", "Уведомление"):
                            card.pop("_pending_decision", None)

    def _run_shift_playback(self) -> None:
        while not self.stop_event.is_set():
            with self._lock:
                self._restart_event.clear()
                feed_records = self.feed_df.to_dict(orient="records")
                notif_records = self.notif_df.to_dict(orient="records")

            events: List[Tuple[pd.Timestamp, int, str, dict]] = []
            for row in feed_records:
                if pd.notna(row.get("ts")):
                    events.append((pd.Timestamp(row["ts"]), 0, "feed", row))
            for row in notif_records:
                if pd.notna(row.get("sent_ts")):
                    events.append((pd.Timestamp(row["sent_ts"]), 1, "smartnotif", row))

            events.sort(key=lambda x: (x[0], x[1]))
            if not events:
                print("[Симулятор] Нет событий в выбранной смене.")
                while not self.stop_event.is_set() and not self._restart_event.is_set():
                    self._restart_event.wait(timeout=0.2)
                continue

            first_ts = events[0][0]
            last_ts = events[-1][0]
            with self._lock:
                if self.stop_event.is_set() or self._restart_event.is_set():
                    continue
                self.ctx.shift_start_ts = first_ts
                self.ctx.shift_end_ts = last_ts
                self.ctx.set_clock_anchor(first_ts, speed=self.playback_speed, paused=self.paused)
                sid_val = self.ctx.selected_shift_id
                did_val = self.ctx.selected_driver_id

            sid_label = f"Смена #{sid_val}" if sid_val is not None else "Смена"
            did_label = f" (водитель #{did_val})" if did_val is not None else ""
            mode_label = "1:1 ДЕМО" if not self.allow_sim_controls else f"отладка {self.playback_speed:g}x"
            print(f"[Симулятор] {sid_label}{did_label} [{mode_label}]: событий {len(events)}. Старт: {first_ts}")

            strict_realtime = (not self.allow_sim_controls) and (self.max_event_gap_sec == 0.0)
            playback_start_mono = time.monotonic()
            prev_ts = first_ts

            for event_ts, _, ev_type, payload in events:
                if self.stop_event.is_set() or self._restart_event.is_set():
                    break

                if strict_realtime:
                    target_mono = playback_start_mono + (event_ts - first_ts).total_seconds()
                    wait_sec = target_mono - time.monotonic()
                    if wait_sec > 0:
                        if not self._interruptible_sleep(wait_sec):
                            break
                else:
                    dt_sec = (event_ts - prev_ts).total_seconds()
                    if dt_sec > 0:
                        capped_dt = min(dt_sec, self.max_event_gap_sec) if self.max_event_gap_sec > 0 else dt_sec
                        sleep_sec = capped_dt / max(self.playback_speed, 0.1)
                        if not self._interruptible_sleep(sleep_sec):
                            break
                    elif self.paused:
                        if not self._interruptible_sleep(0.0):
                            break
                prev_ts = event_ts

                with self._lock:
                    if self.stop_event.is_set() or self._restart_event.is_set():
                        break
                    self._process_single_event(event_ts, ev_type, payload)

            if not self.stop_event.is_set() and not self._restart_event.is_set():
                with self._lock:
                    if self.stop_event.is_set() or self._restart_event.is_set():
                        continue
                    self.ctx.shift_finished = True
                    self.ctx.current_sim_ts = last_ts
                    summary_data = self.cmd_handler.build_shift_summary()
                    self.ctx.shift_summary = summary_data
                    summary = (
                        f"Смена окончена: {summary_data['rides_count']} поездок, "
                        f"заработано {summary_data['earnings']} рублей"
                    )
                    self._speak_info_hint(summary, desc="Итог смены", force_audio=True)
                print(f"\n[Симулятор] {summary}. Все события записаны в {self.log_path}.")
                # Ждём возможного перезапуска смены вместо завершения потока
                while not self.stop_event.is_set() and not self._restart_event.is_set():
                    self._restart_event.wait(timeout=0.2)

    def run(self, silence_threshold: float = 0.015) -> None:
        if self.web_port and self.web_port > 0:
            from web.server import start_web_server
            start_web_server(self, port=self.web_port)
            url = f"http://127.0.0.1:{self.web_port}"
            print(f"[Web UI] Симулятор смены доступен по адресу: {url}")
            try:
                webbrowser.open(url)
            except Exception:
                pass

        self._ensure_playback_thread()

        try:
            if self.stt is not None:
                self.stt.listen_forever(
                    on_command=self._on_voice_command,
                    silence_threshold=silence_threshold,
                )
            else:
                while not self.stop_event.is_set():
                    time.sleep(0.2)
        finally:
            self.stop_event.set()
            self._restart_event.set()
