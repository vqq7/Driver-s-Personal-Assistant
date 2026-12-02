import os
import threading
import webbrowser
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app.command_handler import VoiceCommandHandler
from engine.decision import DecisionEngine, _norm_zone, _safe_float
from engine.formatters import format_pickup_for_tts
from models import DriverCommand, OrderDecision, ShiftContext, ValidationRules
from services.csv_logger import ShiftCsvLogger
from services.tts import FastLocalTTS
from stt.listener import ContinuousVoiceAssistant


class DriveeAssistantApp:
    # Время жизни смарт-уведомления на экране водителя (сек)
    SMART_NOTIF_TTL_SEC = 15.0
    # Максимальная пауза между событиями при проигрывании (0 = точное реальное время)
    DEFAULT_MAX_EVENT_GAP_SEC = 30.0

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
        excel_bom: bool = True,
    ):
        self.data_dir = data_dir
        self.log_path = log_path
        self.playback_speed = max(playback_speed, 0.1)
        self.web_port = web_port
        self.demand_path = demand_path
        self.distances_path = distances_path
        self.max_event_gap_sec = max(0.0, float(max_event_gap_sec))
        self.excel_bom = excel_bom
        self.paused = False

        self._lock = threading.Lock()
        self.stop_event = threading.Event()
        self._restart_event = threading.Event()
        self._playback_thread: Optional[threading.Thread] = None

        self.tts = FastLocalTTS(rate=215)
        self.logger = ShiftCsvLogger(log_path=log_path, excel_bom=excel_bom)

        self._load_shift_data(data_dir)

        rules = self._build_validation_rules()
        self.stt = ContinuousVoiceAssistant(
            model_name="v2_ctc",
            use_wake_word=use_wake_word,
            wake_similarity=75.0,
            cmd_similarity=75.0,
            rules=rules,
        )

    def _build_validation_rules(self) -> ValidationRules:
        known_zones = None
        if self.zd_df is not None and "zone" in self.zd_df.columns:
            parsed = set(pd.to_numeric(self.zd_df["zone"], errors="coerce").dropna().astype(int).unique())
            # Включаем проверку списка зон только для полной карты города (>= 20 зон)
            if len(parsed) >= 20:
                known_zones = parsed
        return ValidationRules(
            min_bid_rub=50,
            max_bid_rub=50_000,
            min_pickup_km=0.2,
            max_pickup_km=30.0,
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

    def _load_shift_data(self, data_dir: str) -> None:
        self.data_dir = data_dir
        p = lambda f: os.path.join(data_dir, f)

        orders_df = pd.read_csv(p("orders.csv"), low_memory=False)
        self.orders_map: Dict[int, dict] = {}
        for row in orders_df.to_dict(orient="records"):
            oid_num = _safe_float(row.get("order_id"))
            if oid_num is not None:
                self.orders_map[int(oid_num)] = row

        feed_path = p("feed_snapshots.csv")
        self.feed_df = (
            pd.read_csv(feed_path, parse_dates=["ts"], low_memory=False)
            if os.path.exists(feed_path)
            else pd.DataFrame(columns=["ts", "order_ids", "pickup_m"])
        )

        notif_path = p("smart_notifications.csv")
        self.notif_df = (
            pd.read_csv(notif_path, parse_dates=["sent_ts"], low_memory=False)
            if os.path.exists(notif_path)
            else pd.DataFrame(columns=["sent_ts", "order_id", "pickup_m"])
        )

        zd_file = self._resolve_aux_csv(data_dir, "zone_demand.csv", self.demand_path)
        dist_file = self._resolve_aux_csv(data_dir, "zone_distances.csv", self.distances_path)
        self.zd_df = pd.read_csv(zd_file, low_memory=False) if zd_file else None
        self.dist_df = pd.read_csv(dist_file, low_memory=False) if dist_file else None

        start_ts = self._detect_start_ts()
        self.ctx = ShiftContext(shift_start_ts=start_ts, current_sim_ts=start_ts)
        self.engine = DecisionEngine(zone_demand_df=self.zd_df, zone_distances_df=self.dist_df)
        self.cmd_handler = VoiceCommandHandler(
            engine=self.engine,
            orders_map=self.orders_map,
            ctx=self.ctx,
            tts=self.tts,
            logger=self.logger,
        )

    def _ensure_playback_thread(self) -> None:
        if self._playback_thread is None or not self._playback_thread.is_alive():
            self._playback_thread = threading.Thread(target=self._run_shift_playback, daemon=True)
            self._playback_thread.start()

    def reload_data_dir(self, new_data_dir: str) -> bool:
        if not os.path.exists(os.path.join(new_data_dir, "orders.csv")):
            return False
        with self._lock:
            self.paused = False
            self.logger = ShiftCsvLogger(log_path=self.log_path, excel_bom=self.excel_bom)
            self._load_shift_data(new_data_dir)
            if hasattr(self, "stt"):
                self.stt.rules = self._build_validation_rules()
            self._restart_event.set()
            self._ensure_playback_thread()
        return True

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self.paused = bool(paused)

    def set_speed(self, speed: float) -> None:
        with self._lock:
            self.playback_speed = max(0.1, min(20.0, float(speed)))

    def set_wake_word(self, enabled: bool) -> None:
        with self._lock:
            if hasattr(self, "stt"):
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

    def execute_text_command(self, text: str) -> None:
        cmd = self.stt.process_text_command(text)
        if cmd is not None:
            self._on_voice_command(cmd)

    def get_ui_state(self) -> Dict[str, Any]:
        with self._lock:
            st = self.engine.state
            clean_notifs = [
                {k: v for k, v in card.items() if not k.startswith("_")}
                for card in self.ctx.active_smart_notifs.values()
            ]
            return {
                "data_dir": self.data_dir,
                "sim_ts": self.ctx.sim_ts_str(),
                "shift_finished": self.ctx.shift_finished,
                "paused": self.paused,
                "playback_speed": self.playback_speed,
                "use_wake_word": bool(getattr(self.stt, "use_wake_word", False)) if hasattr(self, "stt") else False,
                "active_order_id": self.ctx.active_order_id,
                "active_recommended_bid": self.ctx.active_recommended_bid,
                "state": {
                    "min_price": st.min_price,
                    "max_pickup_km": st.max_pickup_km,
                    "excluded_zones": sorted(list(st.excluded_zones)),
                    "quiet": st.quiet,
                    "earnings": st.earnings,
                    "rides_count": st.rides_count,
                    "current_zone": st.current_zone,
                },
                "feed_cards": list(self.ctx.feed_cards),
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

    def _speak_info_hint(self, text: str, desc: str = "") -> None:
        sim_ts = self.ctx.sim_ts_str()
        allow_audio = not self.engine.state.quiet
        real_ts = self.tts.speak(text, allow_audio=allow_audio)
        self.logger.log_assistant(sim_ts, text, real_ts, action="info")
        self._push_event_log({
            "ts": sim_ts,
            "speaker": "assistant",
            "text": text,
            "action": "info",
            "order_id": None,
            "bid": None,
        })
        mute_tag = "" if allow_audio else " [без звука]"
        print(f"💡 [Подсказка -> info{mute_tag}] '{text}' ({desc})")

    def _check_proactive_hints(self, event_ts: pd.Timestamp) -> None:
        """Проверяет длительность работы без перерыва и простой между заказами."""
        if self.engine.state.quiet:
            return

        work_hours = (event_ts - self.ctx.shift_start_ts).total_seconds() / 3600.0
        if work_hours >= 4.0 and not self.engine.state.fatigue_warned:
            self.engine.state.fatigue_warned = True
            self._speak_info_hint("Вы долго без перерыва, советую отдохнуть", desc=f"На линии {work_hours:.1f} ч")
            return

        ref_ts = self.engine.state.last_ride_ts or self.engine.last_announced_ts or self.ctx.shift_start_ts
        idle_sec = (event_ts - ref_ts).total_seconds()
        last_hint_gap = (
            (event_ts - self.engine.state.idle_hint_sent_ts).total_seconds()
            if self.engine.state.idle_hint_sent_ts is not None
            else 9999.0
        )
        if idle_sec >= 240.0 and last_hint_gap >= 300.0:
            best_zone, dist_km = self.engine.recommend_best_zone(
                self.engine.state.current_zone,
                current_ts=event_ts,
            )
            if best_zone and str(best_zone) != str(self.engine.state.current_zone):
                self.engine.state.idle_hint_sent_ts = event_ts
                if dist_km is not None:
                    dist_str = format_pickup_for_tts(dist_km * 1000.0)
                    phrase = f"Здесь тихо, до зоны {best_zone} {dist_str}"
                else:
                    phrase = f"Здесь тихо, в зоне {best_zone} больше заказов"
                self._speak_info_hint(phrase, desc=f"Простой {int(idle_sec)} с")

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

        # Если у смарт-уведомления цена есть в payload, а в orders.csv пусто — подставляем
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

        card_info = {
            "order_id": oid,
            "source": source,
            "price": pax_price,
            "rec_price": rec_price,
            "pickup_km": round(pickup_m / 1000.0, 1),
            "trip_km": trip_km,
            "from_zone": _norm_zone(eval_order.get("from_zone", "")),
            "to_zone": _norm_zone(eval_order.get("to_zone", "")),
            "profitable": decision.is_profitable,
            "recommended": decision.is_profitable,
            "recommended_bid": decision.recommended_bid,
            "score_hourly": round(decision.score_hourly),
            "reason": decision.reason,
        }

        if not decision.is_profitable and oid not in self.engine.state.announced_orders:
            self._record_hidden_order(oid, eval_order, pickup_m, decision.reason, source)

        return card_info, decision

    def _announce_decision(
        self,
        decision: OrderDecision,
        event_ts: pd.Timestamp,
        prefix_icon: str,
        label: str,
    ) -> None:
        """Озвучивает выгодный заказ, фиксирует в log.csv с action='recommend' и делает его активным."""
        if not decision.should_speak or self.engine.state.quiet:
            return

        oid = decision.order_id
        sim_ts = self.ctx.sim_ts_str()
        self.engine.mark_announced(oid, event_ts)
        self.ctx.active_order_id = oid
        self.ctx.active_order_score = decision.score_hourly
        self.ctx.active_recommended_bid = decision.recommended_bid

        print(f"[{sim_ts}] {prefix_icon} {label} #{oid}: {decision.speech_text} ({decision.score_hourly:.0f} ₽/ч)")

        real_ts = self.tts.speak(decision.speech_text, allow_audio=True)
        self.logger.log_assistant(
            sim_ts=sim_ts,
            text=decision.speech_text,
            real_start_ts=real_ts,
            action=decision.action,
            order_id=oid,
            bid=decision.recommended_bid,
        )
        self._push_event_log({
            "ts": sim_ts,
            "speaker": "assistant",
            "text": decision.speech_text,
            "action": decision.action,
            "order_id": oid,
            "bid": decision.recommended_bid,
        })

    def _interruptible_sleep(self, seconds: float) -> bool:
        """Ждёт заданное время с поддержкой паузы, смены скорости и мгновенного перезапуска."""
        step = 0.2
        remaining = seconds
        while remaining > 0 or self.paused:
            if self.stop_event.is_set() or self._restart_event.is_set():
                return False
            if self.paused:
                if self._restart_event.wait(timeout=0.2):
                    return False
                continue
            chunk = min(step, remaining)
            if self._restart_event.wait(timeout=chunk):
                return False
            remaining -= chunk
        return not self.stop_event.is_set()

    def _run_shift_playback(self) -> None:
        while not self.stop_event.is_set():
            self._restart_event.clear()
            events: List[Tuple[pd.Timestamp, int, str, dict]] = []
            for row in self.feed_df.to_dict(orient="records"):
                if pd.notna(row.get("ts")):
                    events.append((pd.Timestamp(row["ts"]), 0, "feed", row))
            for row in self.notif_df.to_dict(orient="records"):
                if pd.notna(row.get("sent_ts")):
                    events.append((pd.Timestamp(row["sent_ts"]), 1, "smartnotif", row))

            events.sort(key=lambda x: (x[0], x[1]))
            if not events:
                print("[Симулятор] Нет событий в CSV-файлах.")
                return

            print(f"[Симулятор] Загружено событий: {len(events)}. Старт смены: {self.ctx.shift_start_ts}")

            with self._lock:
                best_zone, _ = self.engine.recommend_best_zone(current_ts=self.ctx.shift_start_ts)
                if best_zone:
                    self._speak_info_hint(f"В зоне {best_zone} сейчас высокий спрос, удачной смены", desc="Старт смены")

            prev_ts = events[0][0]

            for event_ts, _, ev_type, payload in events:
                if self.stop_event.is_set() or self._restart_event.is_set():
                    break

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
                    self.ctx.current_sim_ts = event_ts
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
                            self._check_proactive_hints(event_ts)
                            continue

                        ids = [int(float(x)) for x in raw_ids.split(";") if x and x.lower() != "nan"]
                        pickups = [float(x) for x in raw_pickups.split(";") if x and x.lower() != "nan"]
                        self.ctx.visible_feed_orders = set(ids)

                        if (
                            self.ctx.active_order_id is not None
                            and self.ctx.active_order_id not in self.ctx.visible_feed_orders
                            and self.ctx.active_order_id not in self.ctx.active_smart_notifs
                        ):
                            self.ctx.active_order_id = None
                            self.ctx.active_order_score = 0.0

                        new_cards: List[dict] = []
                        speak_candidates: List[OrderDecision] = []

                        for oid, pickup_m in zip(ids, pickups):
                            res = self._build_card_and_decision(oid, pickup_m, event_ts, "feed", is_expired=False)
                            if res:
                                card, decision = res
                                new_cards.append(card)
                                if decision.should_speak:
                                    speak_candidates.append(decision)

                        new_cards.sort(key=lambda c: (bool(c["profitable"]), c["score_hourly"]), reverse=True)
                        self.ctx.feed_cards = new_cards

                        # Озвучиваем самый выгодный новый заказ снимка
                        if speak_candidates:
                            best_decision = max(speak_candidates, key=lambda d: d.score_hourly)
                            self._announce_decision(best_decision, event_ts, "📢", "Лента")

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
                                self.ctx.active_smart_notifs[oid] = card
                                if decision.should_speak:
                                    self._announce_decision(decision, event_ts, "⚡", "Уведомление")

                    self._check_proactive_hints(event_ts)

            if not self._restart_event.is_set():
                with self._lock:
                    self.ctx.shift_finished = True
                    st = self.engine.state
                    summary = f"Смена окончена: {st.rides_count} поездок, заработано {st.earnings} рублей"
                    self._speak_info_hint(summary, desc="Итог смены")
                print(f"\n[Симулятор] {summary}. Все события записаны в {self.log_path}.")
                break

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
            self.stt.listen_forever(
                on_command=self._on_voice_command,
                silence_threshold=silence_threshold,
            )
        finally:
            self.stop_event.set()
            self._restart_event.set()
