import os
import threading
import time
import webbrowser
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from app.command_handler import VoiceCommandHandler
from engine.decision import DecisionEngine
from models import DriverCommand, OrderDecision, ShiftContext, ValidationRules
from services.csv_logger import ShiftCsvLogger
from services.tts import FastLocalTTS
from stt.listener import ContinuousVoiceAssistant


class DriveeAssistantApp:
    # Время жизни смарт-уведомления на экране водителя (сек), чтобы не озвучить истёкшее (-2 балла)
    SMART_NOTIF_TTL_SEC = 15.0
    # Максимальная пауза между событиями при проигрывании (защита от 30+ мин разрывов между сменами)
    MAX_EVENT_GAP_SEC = 30.0

    def __init__(
        self,
        data_dir: str,
        log_path: str = "log.csv",
        playback_speed: float = 1.0,
        use_wake_word: bool = True,
        web_port: int = 8080,
    ):
        self.data_dir = data_dir
        self.log_path = log_path
        self.playback_speed = max(playback_speed, 0.1)
        self.web_port = web_port
        self._lock = threading.Lock()
        self.stop_event = threading.Event()
        self._restart_event = threading.Event()

        self.tts = FastLocalTTS(rate=215)
        self.logger = ShiftCsvLogger(log_path=log_path)

        self._load_shift_data(data_dir)

        known_zones = (
            set(pd.to_numeric(self.zd_df["zone"], errors="coerce").dropna().astype(int).unique())
            if self.zd_df is not None
            else None
        )
        rules = ValidationRules(
            min_bid_rub=50,
            max_bid_rub=50_000,
            min_pickup_km=0.2,
            max_pickup_km=30.0,
            valid_zones=known_zones,
        )
        self.stt = ContinuousVoiceAssistant(
            model_name="v2_ctc",
            use_wake_word=use_wake_word,
            wake_similarity=75.0,
            cmd_similarity=75.0,
            rules=rules,
        )

    def _load_shift_data(self, data_dir: str) -> None:
        self.data_dir = data_dir
        p = lambda f: os.path.join(data_dir, f)
        orders_df = pd.read_csv(p("orders.csv"), low_memory=False)
        self.orders_map: Dict[int, dict] = {
            int(row["order_id"]): row for row in orders_df.to_dict(orient="records")
        }

        self.feed_df = pd.read_csv(p("feed_snapshots.csv"), parse_dates=["ts"], low_memory=False)
        self.notif_df = pd.read_csv(p("smart_notifications.csv"), parse_dates=["sent_ts"], low_memory=False)

        self.zd_df = pd.read_csv(p("zone_demand.csv"), low_memory=False) if os.path.exists(p("zone_demand.csv")) else None
        self.dist_df = pd.read_csv(p("zone_distances.csv"), low_memory=False) if os.path.exists(p("zone_distances.csv")) else None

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

    def reload_data_dir(self, new_data_dir: str) -> bool:
        if not os.path.exists(os.path.join(new_data_dir, "orders.csv")):
            return False
        with self._lock:
            self._load_shift_data(new_data_dir)
            self._restart_event.set()
        return True

    def _detect_start_ts(self) -> pd.Timestamp:
        candidates = []
        if len(self.feed_df) > 0:
            candidates.append(self.feed_df["ts"].min())
        if len(self.notif_df) > 0:
            candidates.append(self.notif_df["sent_ts"].min())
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
            return {
                "data_dir": self.data_dir,
                "sim_ts": self.ctx.sim_ts_str(),
                "shift_finished": self.ctx.shift_finished,
                "playback_speed": self.playback_speed,
                "active_order_id": self.ctx.active_order_id,
                "active_recommended_bid": self.ctx.active_recommended_bid,
                "state": {
                    "min_price": st.min_price,
                    "max_pickup_km": st.max_pickup_km,
                    "excluded_zones": sorted(list(st.excluded_zones)),
                    "exclude_outside_city": st.exclude_outside_city,
                    "quiet": st.quiet,
                    "earnings": st.earnings,
                    "rides_count": st.rides_count,
                    "current_zone": st.current_zone,
                },
                "feed_cards": list(self.ctx.feed_cards),
                "smart_notifs": list(self.ctx.active_smart_notifs.values()),
                "hidden_orders": list(self.ctx.hidden_orders[-25:]),
                "event_log": list(self.ctx.event_log[-30:]),
            }

    def _record_hidden_order(self, oid: int, order: dict, pickup_m: float, reason: str, source: str) -> None:
        if any(h["order_id"] == oid and h["reason"] == reason for h in self.ctx.hidden_orders[-15:]):
            return
        self.ctx.hidden_orders.append({
            "ts": self.ctx.sim_ts_str(),
            "order_id": oid,
            "source": source,
            "price": int(order["passenger_price"]),
            "pickup_km": round(pickup_m / 1000.0, 1),
            "from_zone": str(order.get("from_zone", "")),
            "to_zone": str(order.get("to_zone", "")),
            "reason": reason,
        })
        if len(self.ctx.hidden_orders) > 60:
            self.ctx.hidden_orders.pop(0)

    def _speak_info_hint(self, text: str, desc: str = "") -> None:
        sim_ts = self.ctx.sim_ts_str()
        real_ts = self.tts.speak(text)
        self.logger.log_assistant(sim_ts, text, real_ts, action="info")
        self.ctx.event_log.append({
            "ts": sim_ts,
            "speaker": "assistant",
            "text": text,
            "action": "info",
            "order_id": None,
            "bid": None,
        })
        print(f"💡 [Подсказка -> info] '{text}' ({desc})")

    def _check_proactive_hints(self, event_ts: pd.Timestamp) -> None:
        """Проверяет усталость и длительный простой между заказами (Раздел 3 PDF)."""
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
            best_zone, dist_km = self.engine.recommend_best_zone(self.engine.state.current_zone)
            if best_zone and str(best_zone) != str(self.engine.state.current_zone):
                self.engine.state.idle_hint_sent_ts = event_ts
                if dist_km is not None:
                    phrase = f"Здесь тихо, в {dist_km:.1f} км зона {best_zone} активнее".replace(".", ",")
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
    ) -> Optional[Tuple[dict, OrderDecision]]:
        order = self.orders_map.get(oid)
        if not order or oid in self.engine.state.closed_orders:
            return None

        decision = self.engine.evaluate_order(
            order=order,
            straight_pickup_m=pickup_m,
            current_ts=event_ts,
            source=source,
            is_expired=is_expired,
        )

        card_info = {
            "order_id": oid,
            "source": source,
            "price": int(order["passenger_price"]),
            "rec_price": int(order["recommended_price"]),
            "pickup_km": round(pickup_m / 1000.0, 1),
            "trip_km": round(float(order["trip_distance_m"]) / 1000.0, 1),
            "from_zone": str(order.get("from_zone", "")),
            "to_zone": str(order.get("to_zone", "")),
            "profitable": decision.is_profitable,
            "recommended": decision.is_profitable,
            "recommended_bid": decision.recommended_bid,
            "score_hourly": round(decision.score_hourly),
            "reason": decision.reason,
        }

        if not decision.is_profitable and oid not in self.engine.state.announced_orders:
            self._record_hidden_order(oid, order, pickup_m, decision.reason, source)

        return card_info, decision

    def _announce_best_decision(
        self,
        decision: OrderDecision,
        event_ts: pd.Timestamp,
        prefix_icon: str,
        label: str,
    ) -> None:
        """
        Озвучивает и делает активным только самый выгодный заказ.
        Если на экране уже есть активный заказ с более высокой доходностью — не перебивает его худшим.
        """
        if not decision.should_speak:
            return

        current_active = self.ctx.active_order_id
        current_active_still_visible = (
            current_active is not None
            and current_active not in self.engine.state.closed_orders
            and (
                current_active in self.ctx.visible_feed_orders
                or current_active in self.ctx.active_smart_notifs
            )
        )
        if current_active_still_visible and decision.score_hourly <= self.ctx.active_order_score:
            return

        oid = decision.order_id
        sim_ts = self.ctx.sim_ts_str()
        self.engine.mark_announced(oid, event_ts)
        self.ctx.active_order_id = oid
        self.ctx.active_order_score = decision.score_hourly
        self.ctx.active_recommended_bid = decision.recommended_bid

        print(f"[{sim_ts}] {prefix_icon} {label} #{oid}: {decision.speech_text} ({decision.score_hourly:.0f} ₽/ч)")

        real_ts = self.tts.speak(decision.speech_text)
        self.logger.log_assistant(
            sim_ts=sim_ts,
            text=decision.speech_text,
            real_start_ts=real_ts,
            action=decision.action,
            order_id=oid,
            bid=decision.recommended_bid,
        )
        self.ctx.event_log.append({
            "ts": sim_ts,
            "speaker": "assistant",
            "text": decision.speech_text,
            "action": decision.action,
            "order_id": oid,
            "bid": decision.recommended_bid,
        })

    def _run_shift_playback(self) -> None:
        while not self.stop_event.is_set():
            self._restart_event.clear()
            events: List[Tuple[pd.Timestamp, str, dict]] = []
            for row in self.feed_df.to_dict(orient="records"):
                events.append((row["ts"], "feed", row))
            for row in self.notif_df.to_dict(orient="records"):
                events.append((row["sent_ts"], "smartnotif", row))

            events.sort(key=lambda x: x[0])
            if not events:
                print("[Симулятор] Нет событий в CSV-файлах.")
                return

            print(f"[Симулятор] Загружено событий: {len(events)}. Старт смены: {self.ctx.shift_start_ts}")

            with self._lock:
                best_zone, _ = self.engine.recommend_best_zone()
                if best_zone:
                    self._speak_info_hint(f"В зоне {best_zone} сейчас высокий спрос, удачной смены", desc="Старт смены")

            prev_ts = events[0][0]

            for event_ts, ev_type, payload in events:
                if self.stop_event.is_set() or self._restart_event.is_set():
                    break

                dt_sec = (event_ts - prev_ts).total_seconds()
                if dt_sec > 0:
                    sleep_sec = min(dt_sec, self.MAX_EVENT_GAP_SEC) / self.playback_speed
                    time.sleep(sleep_sec)
                prev_ts = event_ts

                with self._lock:
                    self.ctx.current_sim_ts = event_ts
                    if pd.notna(payload.get("driver_zone")):
                        self.engine.state.current_zone = str(int(float(payload["driver_zone"])))

                    # Очищаем просроченные смарт-уведомления (> 15 сек)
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
                        if not raw_ids or raw_ids == "nan":
                            self.ctx.visible_feed_orders.clear()
                            self.ctx.feed_cards.clear()
                            if self.ctx.active_order_id not in self.ctx.active_smart_notifs:
                                self.ctx.active_order_id = None
                                self.ctx.active_order_score = 0.0
                            self._check_proactive_hints(event_ts)
                            continue

                        ids = [int(x) for x in raw_ids.split(";") if x]
                        pickups = [float(x) for x in raw_pickups.split(";") if x]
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

                        # Сортируем карточки в UI от самой выгодной к менее выгодной
                        new_cards.sort(key=lambda c: (bool(c["profitable"]), c["score_hourly"]), reverse=True)
                        self.ctx.feed_cards = new_cards

                        # Из всех новых выгодных заказов снимка выбираем ОДИН самый выгодный (max score_hourly)
                        if speak_candidates:
                            best_decision = max(speak_candidates, key=lambda d: d.score_hourly)
                            self._announce_best_decision(best_decision, event_ts, "📢", "Лента")

                    elif ev_type == "smartnotif":
                        oid = int(payload["order_id"])
                        pickup_m = float(payload["pickup_m"])
                        res = self._build_card_and_decision(oid, pickup_m, event_ts, "smartnotif", is_expired=False)
                        if res:
                            card, decision = res
                            card["_sent_ts"] = event_ts
                            self.ctx.active_smart_notifs[oid] = card
                            if decision.should_speak:
                                self._announce_best_decision(decision, event_ts, "⚡", "Уведомление")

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

        playback_thread = threading.Thread(target=self._run_shift_playback, daemon=True)
        playback_thread.start()

        try:
            self.stt.listen_forever(
                on_command=self._on_voice_command,
                silence_threshold=silence_threshold,
            )
        finally:
            self.stop_event.set()
