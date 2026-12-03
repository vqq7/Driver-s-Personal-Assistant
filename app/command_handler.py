from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from engine.decision import DecisionEngine, _norm_zone, _safe_float
from engine.formatters import format_pickup_for_tts
from models import DriverCommand, ShiftContext
from services.csv_logger import ShiftCsvLogger
from services.tts import FastLocalTTS


class VoiceCommandHandler:
    """Обрабатывает распознанные команды водителя, цепочки команд, выбор заказов и логирование."""

    ORDER_INTENTS = {
        "ACCEPT", "ACCEPT_SLOT", "BID", "BID_SLOT", "BID_DELTA", "BID_DECREASE",
        "BID_RECOMMENDED", "SKIP", "SKIP_SLOT", "REPEAT_ORDER", "QUERY_BID",
        "SELECT_ORDER", "SELECT_ORDER_ZONE", "NEXT_ORDER", "PREV_ORDER",
        "QUERY_BEST_ORDER", "COMPARE_ORDERS", "COMPARE_SLOTS",
    }

    def __init__(
        self,
        engine: DecisionEngine,
        orders_map: Dict[int, dict],
        ctx: ShiftContext,
        tts: FastLocalTTS,
        logger: ShiftCsvLogger,
        sim_control: Optional[Callable[[str], str]] = None,
    ):
        self.engine = engine
        self.orders_map = orders_map
        self.ctx = ctx
        self.tts = tts
        self.logger = logger
        self.sim_control = sim_control
        self._current_driver_end_ts: Optional[str] = None
        self._chain_replies: Optional[List[str]] = None

        self._handlers: Dict[str, Callable[[DriverCommand, str], None]] = {
            "ACCEPT": self._handle_accept,
            "ACCEPT_SLOT": self._handle_accept_slot,
            "BID": self._handle_bid,
            "BID_SLOT": self._handle_bid_slot,
            "BID_DELTA": self._handle_bid_delta,
            "BID_DECREASE": self._handle_bid_delta,
            "BID_RECOMMENDED": self._handle_bid_recommended,
            "SKIP": self._handle_skip,
            "SKIP_SLOT": self._handle_skip_slot,
            "SELECT_ORDER": self._handle_select_order,
            "SELECT_ORDER_ZONE": self._handle_select_order_zone,
            "NEXT_ORDER": self._handle_next_order,
            "PREV_ORDER": self._handle_prev_order,
            "QUERY_BEST_ORDER": self._handle_query_best_order,
            "QUERY_FEED_COUNT": self._handle_query_feed_count,
            "COMPARE_ORDERS": self._handle_compare_orders,
            "COMPARE_SLOTS": self._handle_compare_slots,
            "REPEAT_ORDER": self._handle_repeat_order,
            "QUERY_BID": self._handle_query_bid,
            "QUERY_MY_ORDERS": self._handle_query_my_orders,
            "COMPLETE_ORDER": self._handle_complete_order,
            "COMPLETE_ORDER_SLOT": self._handle_complete_order_slot,
            "CANCEL_ORDER": self._handle_cancel_order,
            "CANCEL_ORDER_SLOT": self._handle_cancel_order_slot,
            "SWITCH_MY_ORDER": self._handle_switch_my_order,
            "QUERY_MISSED": self._handle_query_missed,
            "SET_FILTERS": self._handle_set_filters,
            "SET_MIN_PRICE": self._handle_set_min_price,
            "SET_MIN_HOURLY": self._handle_set_min_hourly,
            "SET_MAX_DIST": self._handle_set_max_dist,
            "SET_MIN_TRIP_KM": self._handle_set_min_trip_km,
            "SET_MAX_TRIP_KM": self._handle_set_max_trip_km,
            "SET_TARGET_ZONE": self._handle_set_target_zone,
            "RESET_TARGET_ZONE": self._handle_reset_target_zone,
            "EXCLUDE_OUTSIDE_CITY": self._handle_exclude_outside_city,
            "ALLOW_OUTSIDE_CITY": self._handle_allow_outside_city,
            "EXCLUDE_ZONE": self._handle_exclude_zone,
            "UNEXCLUDE_ZONE": self._handle_unexclude_zone,
            "RESET_PRICE_FILTER": self._handle_reset_price_filter,
            "RESET_DIST_FILTER": self._handle_reset_dist_filter,
            "RESET_HOURLY_FILTER": self._handle_reset_hourly_filter,
            "RESET_TRIP_FILTER": self._handle_reset_trip_filter,
            "RESET_ZONES_FILTER": self._handle_reset_zones_filter,
            "RESET_FILTERS": self._handle_reset_filters,
            "QUERY_FILTERS": self._handle_query_filters,
            "SET_GOAL": self._handle_set_goal,
            "QUERY_GOAL": self._handle_query_goal,
            "RESET_GOAL": self._handle_reset_goal,
            "ADD_EXPENSE": self._handle_add_expense,
            "QUERY_NET_PROFIT": self._handle_query_net_profit,
            "QUERY_ZONE_INFO": self._handle_query_zone_info,
            "QUERY_HOURLY_RATE": self._handle_query_hourly_rate,
            "SIM_PAUSE": lambda cmd, ts: self._handle_sim_control("pause", ts),
            "SIM_RESUME": lambda cmd, ts: self._handle_sim_control("resume", ts),
            "SIM_SPEED_UP": lambda cmd, ts: self._handle_sim_control("speed_up", ts),
            "SIM_SPEED_DOWN": lambda cmd, ts: self._handle_sim_control("speed_down", ts),
            "SIM_RESTART": lambda cmd, ts: self._handle_sim_control("restart", ts),
            "PASSENGER_IN": self._handle_passenger_in,
            "PASSENGER_OUT": self._handle_passenger_out,
            "TAKE_BREAK": self._handle_take_break,
            "END_SHIFT": self._handle_end_shift,
            "QUERY_EARNINGS": self._handle_query_earnings,
            "QUERY_DEMAND": self._handle_query_demand,
            "QUERY_STATS": self._handle_query_stats,
            "CALL_PASSENGER": self._handle_call_passenger,
            "END_CALL": self._handle_end_call,
            "MSG_PASSENGER_ARRIVED": self._handle_msg_arrived,
            "MSG_PASSENGER_WAIT": self._handle_msg_wait,
            "MSG_PASSENGER_WHERE": self._handle_msg_where,
            "MSG_PASSENGER_ETA": self._handle_msg_eta,
            "MSG_PASSENGER_TEXT": self._handle_msg_text,
            "OPEN_PASSENGER_CHAT": self._handle_open_passenger_chat,
            "HELP": self._handle_help,
            "WAKE_WORD_OFF": lambda cmd, ts: self._reply(ts, "Слушаю без имени", desc="Активация по имени выключена"),
            "WAKE_WORD_ON": lambda cmd, ts: self._reply(ts, "Откликаюсь на имя Драйви", desc="Активация по имени включена"),
        }

    @staticmethod
    def _calc_latency_ms(driver_end_ts: Optional[str], assistant_start_ts: str) -> Optional[int]:
        if not driver_end_ts:
            return None
        try:
            t0 = datetime.strptime(driver_end_ts, "%Y-%m-%d %H:%M:%S.%f")
            t1 = datetime.strptime(assistant_start_ts, "%Y-%m-%d %H:%M:%S.%f")
            ms = int(round((t1 - t0).total_seconds() * 1000.0))
            return max(0, ms)
        except Exception:
            return None

    def _push_ui_event(
        self,
        speaker: str,
        text: str,
        action: str,
        order_id: Optional[int] = None,
        bid: Optional[int] = None,
        latency_ms: Optional[int] = None,
    ) -> None:
        self.ctx.event_log.append({
            "ts": self.ctx.sim_ts_str(),
            "speaker": speaker,
            "text": text,
            "action": action,
            "order_id": order_id,
            "bid": bid,
            "latency_ms": latency_ms,
        })
        if len(self.ctx.event_log) > 100:
            self.ctx.event_log.pop(0)

    def _reply(
        self,
        sim_ts: str,
        text: str,
        action: str = "info",
        order_id: Optional[int] = None,
        bid: Optional[int] = None,
        desc: str = "",
        force_audio: bool = False,
    ) -> None:
        if self._chain_replies is not None:
            self._chain_replies.append(text)
            return
        allow_audio = force_audio or (not self.engine.state.quiet)
        real_ts = self.tts.speak(text, allow_audio=allow_audio)
        latency_ms = self._calc_latency_ms(self._current_driver_end_ts, real_ts)
        self.logger.log_assistant(sim_ts, text, real_ts, action=action, order_id=order_id, bid=bid)
        self._push_ui_event("assistant", text, action, order_id=order_id, bid=bid, latency_ms=latency_ms)
        mute_tag = "" if allow_audio else " [без звука]"
        lat_tag = f" ({latency_ms} мс)" if latency_ms is not None else ""
        info_suffix = f" ({desc})" if desc else ""
        print(f"🤖 [Ассистент -> {action}{mute_tag}{lat_tag}] '{text}'{info_suffix}")

    def get_ordered_visible_cards(self) -> List[Dict[str, Any]]:
        """Возвращает единый нумерованный список видимых заказов (уведомления + лента)."""
        closed = self.engine.state.closed_orders
        ordered: List[Dict[str, Any]] = []
        seen: set = set()

        notif_cards = sorted(
            [c for oid, c in self.ctx.active_smart_notifs.items() if oid in self.orders_map and oid not in closed],
            key=lambda c: (bool(c.get("profitable", False)), float(c.get("score_hourly", 0.0)), int(c.get("price", 0))),
            reverse=True,
        )
        for c in notif_cards:
            oid = int(c["order_id"])
            if oid not in seen:
                seen.add(oid)
                ordered.append(c)

        for c in self.ctx.feed_cards:
            oid = int(c.get("order_id", -1))
            if oid in self.orders_map and oid not in closed and oid not in seen:
                seen.add(oid)
                ordered.append(c)

        for idx, c in enumerate(ordered, start=1):
            c["slot"] = idx
        return ordered

    def _find_card_by_slot(self, slot: int) -> Optional[Dict[str, Any]]:
        cards = self.get_ordered_visible_cards()
        if 1 <= slot <= len(cards):
            return cards[slot - 1]
        return None

    def _resolve_target_order(self, slot: Optional[int] = None) -> Tuple[Optional[int], Optional[int], str]:
        """Выбирает заказ для команды по номеру слота, активному заказу или первому заказу на экране."""
        cards = self.get_ordered_visible_cards()
        if not cards:
            return None, None, "нет доступных заказов на экране"

        if slot is not None:
            if 1 <= slot <= len(cards):
                c = cards[slot - 1]
                oid = int(c["order_id"])
                return oid, slot, f"заказ №{slot} (#{oid}, {c.get('price')} ₽, {c.get('score_hourly', 0)} ₽/ч)"
            return None, None, f"на экране нет заказа №{slot}"

        active_oid = self.ctx.active_order_id
        if active_oid is not None:
            for c in cards:
                if int(c["order_id"]) == active_oid:
                    s_num = int(c.get("slot", 1))
                    return active_oid, s_num, f"выбранный №{s_num} (#{active_oid}, {c.get('price')} ₽, {c.get('score_hourly', 0)} ₽/ч)"

        best_card = cards[0]
        best_oid = int(best_card["order_id"])
        best_slot = int(best_card.get("slot", 1))
        return (
            best_oid,
            best_slot,
            f"лучший №{best_slot} (#{best_oid} из {len(cards)}, {best_card.get('price')} ₽, {best_card.get('score_hourly', 0)} ₽/ч)",
        )

    def _close_order(self, oid: int) -> None:
        self.engine.state.closed_orders.add(oid)
        self.engine.state.announced_orders.add(oid)
        self.ctx.active_smart_notifs.pop(oid, None)
        self.ctx.feed_cards = [c for c in self.ctx.feed_cards if c.get("order_id") != oid]
        if self.ctx.active_order_id == oid:
            self.ctx.active_order_id = None
            self.ctx.active_order_score = 0.0
            self.ctx.active_recommended_bid = None
        self.get_ordered_visible_cards()

    def _get_active_my_orders(self) -> List[Dict[str, Any]]:
        return [o for o in self.ctx.my_orders if o.get("status") in ("in_progress", "queued")]

    def _sync_ride_timer_from_my_orders(self) -> None:
        in_prog = next((o for o in self.ctx.my_orders if o.get("status") == "in_progress"), None)
        if in_prog is not None:
            self.ctx.ride_end_sim_ts = in_prog.get("_eta_end_ts")
        else:
            self.ctx.ride_end_sim_ts = None

    def _promote_next_queued_order(self) -> Optional[Dict[str, Any]]:
        next_q = next((o for o in self.ctx.my_orders if o.get("status") == "queued"), None)
        if next_q is None:
            self.ctx.ride_end_sim_ts = None
            return None
        next_q["status"] = "in_progress"
        dur_s = float(next_q.get("trip_duration_s", 0.0) or 0.0)
        if dur_s > 0:
            next_q["_eta_end_ts"] = self.ctx.current_sim_ts + pd.Timedelta(seconds=dur_s)
        else:
            next_q["_eta_end_ts"] = None
        self.ctx.ride_end_sim_ts = next_q["_eta_end_ts"]
        return next_q

    def complete_my_order(
        self,
        order_id: Optional[int] = None,
        slot: Optional[int] = None,
        sim_ts: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Завершает взятый заказ и переводит следующий заказ из очереди в работу."""
        ts_str = sim_ts or self.ctx.sim_ts_str()
        active_list = self._get_active_my_orders()
        if not active_list:
            return False, "Нет активных заказов"

        target: Optional[Dict[str, Any]] = None
        if order_id is not None:
            target = next((o for o in active_list if int(o["order_id"]) == int(order_id)), None)
        elif slot is not None and 1 <= slot <= len(active_list):
            target = active_list[slot - 1]
        else:
            target = next((o for o in active_list if o.get("status") == "in_progress"), active_list[0])

        if target is None:
            return False, "Заказ не найден"

        was_in_prog = target.get("status") == "in_progress"
        target["status"] = "completed"
        target["_eta_end_ts"] = None
        oid = int(target["order_id"])
        if self.ctx.active_call and int(self.ctx.active_call.get("order_id", -1)) == oid:
            self.ctx.active_call = None

        remaining = self._get_active_my_orders()
        if was_in_prog and remaining:
            nxt = self._promote_next_queued_order()
            if nxt is not None:
                msg = f"Завершён, следующий в зону {nxt.get('to_zone') or nxt['order_id']}"
                self._reply(ts_str, msg, order_id=int(nxt["order_id"]), desc=f"Завершён #{oid}, активен #{nxt['order_id']}")
                return True, msg
        elif not remaining:
            self.ctx.ride_end_sim_ts = None
            self.engine.set_quiet(False)
            msg = "Заказ завершён, снова на линии"
            self._reply(ts_str, msg, order_id=oid, desc=f"Завершён #{oid}", force_audio=True)
            return True, msg

        msg = f"Заказ завершён, осталось {len(remaining)}"
        self._reply(ts_str, msg, order_id=oid, desc=f"Завершён #{oid}")
        return True, msg

    def cancel_my_order(
        self,
        order_id: Optional[int] = None,
        slot: Optional[int] = None,
        sim_ts: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Отменяет взятый заказ, корректирует выручку и освобождает линию при пустой очереди."""
        ts_str = sim_ts or self.ctx.sim_ts_str()
        active_list = self._get_active_my_orders()
        if not active_list:
            return False, "Нет активных заказов"

        target: Optional[Dict[str, Any]] = None
        if order_id is not None:
            target = next((o for o in active_list if int(o["order_id"]) == int(order_id)), None)
        elif slot is not None and 1 <= slot <= len(active_list):
            target = active_list[slot - 1]
        else:
            target = next((o for o in active_list if o.get("status") == "in_progress"), active_list[0])

        if target is None:
            return False, "Заказ не найден"

        was_in_prog = target.get("status") == "in_progress"
        target["status"] = "cancelled"
        target["_eta_end_ts"] = None
        oid = int(target["order_id"])
        if self.ctx.active_call and int(self.ctx.active_call.get("order_id", -1)) == oid:
            self.ctx.active_call = None
        price = int(target.get("price", 0))
        dur_s = float(target.get("trip_duration_s", 0.0) or 0.0)

        self.engine.state.earnings = max(0, self.engine.state.earnings - price)
        self.engine.state.rides_count = max(0, self.engine.state.rides_count - 1)
        self.engine.state.active_ride_s = max(0.0, self.engine.state.active_ride_s - dur_s)
        self.engine.state.taken_orders.discard(oid)

        remaining = self._get_active_my_orders()
        if was_in_prog and remaining:
            nxt = self._promote_next_queued_order()
            if nxt is not None:
                msg = f"Отменён, в работе зона {nxt.get('to_zone') or nxt['order_id']}"
                self._reply(ts_str, msg, order_id=oid, desc=f"Отменён #{oid}, активен #{nxt['order_id']}")
                return True, msg
        elif not remaining:
            self.ctx.ride_end_sim_ts = None
            self.engine.set_quiet(False)
            msg = "Заказ отменён, снова на линии"
            self._reply(ts_str, msg, order_id=oid, desc=f"Отменён #{oid}", force_audio=True)
            return True, msg

        msg = f"Заказ отменён, осталось {len(remaining)}"
        self._reply(ts_str, msg, order_id=oid, desc=f"Отменён #{oid}")
        return True, msg

    def activate_my_order(
        self,
        order_id: Optional[int] = None,
        slot: Optional[int] = None,
        sim_ts: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Делает выбранный заказ из очереди активной поездкой."""
        ts_str = sim_ts or self.ctx.sim_ts_str()
        active_list = self._get_active_my_orders()
        if not active_list:
            return False, "Нет активных заказов"

        target: Optional[Dict[str, Any]] = None
        if order_id is not None:
            target = next((o for o in active_list if int(o["order_id"]) == int(order_id)), None)
        elif slot is not None and 1 <= slot <= len(active_list):
            target = active_list[slot - 1]
        if target is None:
            return False, "Заказ не найден"

        for o in active_list:
            if o is target:
                o["status"] = "in_progress"
                dur_s = float(o.get("trip_duration_s", 0.0) or 0.0)
                o["_eta_end_ts"] = (self.ctx.current_sim_ts + pd.Timedelta(seconds=dur_s)) if dur_s > 0 else None
            elif o.get("status") == "in_progress":
                o["status"] = "queued"
                o["_eta_end_ts"] = None

        self._sync_ride_timer_from_my_orders()
        msg = f"В работе заказ в зону {target.get('to_zone') or target['order_id']}"
        self._reply(ts_str, msg, order_id=int(target["order_id"]), desc=f"Активирован #{target['order_id']}")
        return True, msg

    def update_my_order_bid(self, order_id: int, new_bid: int, sim_ts: Optional[str] = None) -> Tuple[bool, str]:
        """Изменяет цену/ставку у взятого или стоящего в очереди заказа."""
        ts_str = sim_ts or self.ctx.sim_ts_str()
        if not (50 <= new_bid <= 50_000):
            return False, "Ставка вне диапазона"
        target = next(
            (o for o in self.ctx.my_orders if int(o["order_id"]) == int(order_id) and o.get("status") in ("in_progress", "queued")),
            None,
        )
        if target is None:
            return False, "Заказ не найден"
        old_price = int(target.get("price", 0))
        delta = int(new_bid) - old_price
        target["price"] = int(new_bid)
        target["type"] = "bid"
        self.engine.state.earnings = max(0, self.engine.state.earnings + delta)
        msg = f"Ставка изменена на {new_bid} рублей"
        self._reply(ts_str, msg, order_id=int(order_id), bid=int(new_bid), desc=f"Обновлена ставка #{order_id}: {old_price} -> {new_bid}")
        return True, msg

    def complete_all_my_orders(self, sim_ts: Optional[str] = None) -> Tuple[bool, str]:
        """Завершает все активные и отложенные заказы и возвращает водителя на линию."""
        ts_str = sim_ts or self.ctx.sim_ts_str()
        active_list = self._get_active_my_orders()
        for o in active_list:
            o["status"] = "completed"
            o["_eta_end_ts"] = None
        self.ctx.ride_end_sim_ts = None
        self.ctx.active_call = None
        self.engine.set_quiet(False)
        msg = "Все заказы завершены, на линии"
        self._reply(ts_str, msg, desc=f"Завершено заказов: {len(active_list)}", force_audio=True)
        return True, msg

    def build_shift_summary(self) -> Dict[str, Any]:
        """Формирует сводную аналитику смены для карточки разбора и итогового ответа."""
        st = self.engine.state
        total_s = max(0.0, (self.ctx.current_sim_ts - self.ctx.shift_start_ts).total_seconds())
        ride_s = min(total_s, max(0.0, float(st.active_ride_s)))
        idle_s = max(0.0, total_s - ride_s)
        hourly = round(st.earnings / (total_s / 3600.0)) if total_s >= 60.0 else st.earnings
        net_profit = st.earnings - st.expenses
        return {
            "earnings": int(st.earnings),
            "expenses": int(st.expenses),
            "net_profit": int(net_profit),
            "shift_goal": int(st.shift_goal),
            "rides_count": int(st.rides_count),
            "shift_minutes": int(round(total_s / 60.0)),
            "ride_minutes": int(round(ride_s / 60.0)),
            "idle_minutes": int(round(idle_s / 60.0)),
            "hourly_rate": int(hourly),
            "best_missed": self.ctx.best_missed_order,
        }

    def _execute_chain(self, sub_cmds: List[DriverCommand], sim_ts: str) -> None:
        """Последовательно выполняет связку команд и выдаёт один короткий ответ."""
        was_quiet_before = self.engine.state.quiet
        self._chain_replies = []
        try:
            for sub in sub_cmds:
                self.engine.apply_command(sub)
                handler = self._handlers.get(sub.intent)
                if handler:
                    handler(sub, sim_ts)
            collected = list(self._chain_replies)
        finally:
            self._chain_replies = None

        if not collected:
            self._reply(sim_ts, "Команды выполнены", desc="Цепочка команд")
            return

        # Объединяем ответы так, чтобы суммарная фраза оставалась короче 12 слов
        combined = "; ".join(collected)
        if len(combined.split()) >= 12:
            combined = collected[-1]
        if len(combined.split()) >= 12:
            combined = " ".join(combined.split()[:11])

        went_quiet = (not was_quiet_before) and self.engine.state.quiet
        intents_desc = " -> ".join(s.intent for s in sub_cmds)
        self._reply(
            sim_ts,
            combined,
            desc=f"Связка: {intents_desc}",
            force_audio=went_quiet,
        )

    def handle(self, cmd: DriverCommand) -> None:
        sim_ts = self.ctx.sim_ts_str()
        self._current_driver_end_ts = cmd.driver_end_ts
        try:
            if cmd.intent == "UNKNOWN":
                print(
                    f"❓ [Не распознана команда] Сказано: '{cmd.raw_text}' | "
                    f"Ближайший шаблон: '{cmd.matched_template}' ({cmd.confidence}%)"
                )
                return

            print(
                f"✅ [Команда распознана] '{cmd.raw_text}' -> {cmd.intent} "
                f"(параметр={cmd.value}, схожесть={cmd.confidence}%, шаблон='{cmd.matched_template}')"
            )

            target_oid: Optional[int] = None
            if cmd.intent in ("ACCEPT_SLOT", "SKIP_SLOT", "SELECT_ORDER") and isinstance(cmd.value, int):
                target_oid, _, _ = self._resolve_target_order(slot=cmd.value)
            elif cmd.intent == "BID_SLOT" and isinstance(cmd.value, dict):
                target_oid, _, _ = self._resolve_target_order(slot=cmd.value.get("slot"))
            elif cmd.intent in self.ORDER_INTENTS:
                target_oid, _, _ = self._resolve_target_order()

            driver_bid: Optional[int] = None
            if cmd.intent == "BID" and isinstance(cmd.value, (int, float)):
                driver_bid = int(cmd.value)
            elif cmd.intent == "BID_SLOT" and isinstance(cmd.value, dict) and isinstance(cmd.value.get("bid"), (int, float)):
                driver_bid = int(cmd.value["bid"])
            elif cmd.intent in ("BID_DELTA", "BID_DECREASE") and target_oid and target_oid in self.orders_map and isinstance(cmd.value, (int, float)):
                base_p = _safe_float(self.orders_map[target_oid].get("passenger_price"))
                if base_p is not None:
                    delta = -int(cmd.value) if cmd.intent == "BID_DECREASE" else int(cmd.value)
                    driver_bid = max(50, int(round(base_p)) + delta)
            elif cmd.intent == "BID_RECOMMENDED" and target_oid:
                card = self.ctx.active_smart_notifs.get(target_oid) or next(
                    (c for c in self.ctx.feed_cards if c.get("order_id") == target_oid), None
                )
                if card and card.get("recommended_bid"):
                    driver_bid = int(card["recommended_bid"])
                elif target_oid in self.orders_map:
                    rec_p = _safe_float(self.orders_map[target_oid].get("recommended_price")) or _safe_float(
                        self.orders_map[target_oid].get("passenger_price")
                    )
                    if rec_p is not None:
                        driver_bid = int(round(rec_p))

            self.logger.log_driver(
                sim_ts=sim_ts,
                text=cmd.raw_text,
                driver_end_real_ts=cmd.driver_end_ts,
                order_id=target_oid,
                bid=driver_bid,
            )
            self._push_ui_event("driver", cmd.raw_text, "command", order_id=target_oid, bid=driver_bid)

            if not cmd.is_valid:
                reply = cmd.error_message or "Некорректное значение"
                print(f"❌ [Ошибка валидации: {cmd.error_code}] {reply}")
                self._reply(sim_ts, reply, desc=f"Ошибка: {cmd.error_code}")
                return

            if cmd.intent == "COMMAND_CHAIN" and isinstance(cmd.value, list):
                self._execute_chain(cmd.value, sim_ts)
                return

            self.engine.apply_command(cmd)

            handler = self._handlers.get(cmd.intent)
            if handler:
                handler(cmd, sim_ts)
            else:
                self._reply(sim_ts, "Команда выполнена", desc=f"Необработанный интент {cmd.intent}")
        finally:
            self._current_driver_end_ts = None

    def build_order_taken_reply(self, action_prefix: str, to_zone: str, queued: bool = False) -> str:
        """Формирует сверхкороткую рекомендацию (5–7 слов) после получения заказа."""
        if queued:
            return f"{action_prefix}, в очередь"
        st = self.engine.state
        if st.shift_goal > 0 and st.earnings >= st.shift_goal and not st.goal_reached_announced:
            st.goal_reached_announced = True
            return f"{action_prefix}, цель выполнена, тихо"
        tz = _norm_zone(to_zone)
        demand = self.engine.get_zone_demand_level(tz, current_ts=self.ctx.current_sim_ts)
        if tz and tz.isdigit() and demand is not None and demand >= 0.8:
            return f"{action_prefix}, в {tz} спрос, тихо"
        best_zone, _ = self.engine.recommend_best_zone(
            current_zone=tz or self.engine.state.current_zone,
            current_ts=self.ctx.current_sim_ts,
        )
        if best_zone and str(best_zone) != tz:
            return f"{action_prefix}, далее {best_zone}, тихо"
        return f"{action_prefix}, тихо"

    def _complete_order_take(
        self,
        oid: int,
        slot: Optional[int],
        order: dict,
        price: int,
        verb: str,
        order_type: str,
        sim_ts: str,
        desc: str,
    ) -> None:
        was_quiet = self.engine.state.quiet
        card = self.ctx.active_smart_notifs.get(oid) or next((c for c in self.ctx.feed_cards if c.get("order_id") == oid), None)
        pickup_km = float(card.get("pickup_km", 0.0)) if card else 0.0
        trip_dist_num = _safe_float(order.get("trip_distance_m"))
        trip_km = round(trip_dist_num / 1000.0, 1) if trip_dist_num is not None else 0.0
        pax_num = _safe_float(order.get("passenger_price"))
        pax_price = int(round(pax_num)) if pax_num is not None else price
        dur_num = _safe_float(order.get("trip_duration_s")) or 0.0

        self.engine.state.earnings += price
        self.engine.state.rides_count += 1
        self.engine.state.taken_orders.add(oid)
        self.engine.state.last_ride_ts = self.ctx.current_sim_ts
        if dur_num > 0:
            self.engine.state.active_ride_s += dur_num

        has_in_progress = any(o.get("status") == "in_progress" for o in self.ctx.my_orders)
        status = "queued" if has_in_progress else "in_progress"
        eta_ts = (self.ctx.current_sim_ts + pd.Timedelta(seconds=dur_num)) if (status == "in_progress" and dur_num > 0) else None
        if status == "in_progress":
            self.ctx.ride_end_sim_ts = eta_ts

        to_z = _norm_zone(order.get("to_zone", ""))
        from_z = _norm_zone(order.get("from_zone", ""))
        if to_z and status == "in_progress":
            self.engine.state.current_zone = to_z

        self.ctx.my_orders.append({
            "order_id": oid,
            "price": int(price),
            "passenger_price": int(pax_price),
            "from_zone": from_z,
            "to_zone": to_z,
            "pickup_km": pickup_km,
            "trip_km": trip_km,
            "trip_duration_s": float(dur_num),
            "taken_ts": sim_ts,
            "status": status,
            "type": order_type,
            "_eta_end_ts": eta_ts,
        })

        if self.ctx.best_missed_order and self.ctx.best_missed_order.get("order_id") == oid:
            self.ctx.best_missed_order = None

        self._close_order(oid)
        prefix = f"№{slot} {verb} {price}" if slot is not None else f"{verb} {price}"
        reply = self.build_order_taken_reply(prefix, to_z, queued=(status == "queued"))
        self.engine.set_quiet(True)
        self._reply(
            sim_ts,
            reply,
            order_id=oid,
            bid=price,
            desc=f"{desc}; статус={status}; тихий режим ВКЛ",
            force_audio=not was_quiet,
        )

    def _take_accept_for_slot(self, slot: Optional[int], sim_ts: str) -> None:
        oid, resolved_slot, pick_reason = self._resolve_target_order(slot=slot)
        if oid and oid in self.orders_map:
            order = self.orders_map[oid]
            pax_num = _safe_float(order.get("passenger_price"))
            if pax_num is None:
                self._reply(sim_ts, "Ошибка данных заказа", desc=f"Некорректная цена у #{oid}")
                return
            price = int(round(pax_num))
            self._complete_order_take(
                oid, resolved_slot, order, price, "беру", "accept", sim_ts,
                desc=f"Выбран {pick_reason}",
            )
        else:
            self._reply(sim_ts, "Заказ не найден" if slot else "Нет активного заказа", desc=pick_reason)

    def _handle_accept(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._take_accept_for_slot(None, sim_ts)

    def _handle_accept_slot(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._take_accept_for_slot(int(cmd.value), sim_ts)

    def _take_bid_for_slot(self, slot: Optional[int], bid_val: int, sim_ts: str) -> None:
        oid, resolved_slot, pick_reason = self._resolve_target_order(slot=slot)
        if oid and oid in self.orders_map:
            order = self.orders_map[oid]
            self._complete_order_take(
                oid, resolved_slot, order, bid_val, "ставлю", "bid", sim_ts,
                desc=f"Ставка {bid_val} ₽ на {pick_reason}",
            )
        else:
            self._reply(sim_ts, "Заказ не найден" if slot else "Нет активного заказа", desc=pick_reason)

    def _handle_bid(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._take_bid_for_slot(None, int(cmd.value), sim_ts)

    def _handle_bid_slot(self, cmd: DriverCommand, sim_ts: str) -> None:
        val = cmd.value if isinstance(cmd.value, dict) else {}
        self._take_bid_for_slot(int(val["slot"]), int(val["bid"]), sim_ts)

    def _handle_bid_delta(self, cmd: DriverCommand, sim_ts: str) -> None:
        delta = -int(cmd.value) if cmd.intent == "BID_DECREASE" else int(cmd.value)
        oid, resolved_slot, pick_reason = self._resolve_target_order()
        if oid and oid in self.orders_map:
            order = self.orders_map[oid]
            pax_num = _safe_float(order.get("passenger_price"))
            if pax_num is None:
                self._reply(sim_ts, "Ошибка данных заказа", desc=f"Некорректная цена у #{oid}")
                return
            bid_val = max(50, int(round(pax_num)) + delta)
            self._complete_order_take(
                oid, resolved_slot, order, bid_val, "ставлю", "bid", sim_ts,
                desc=f"Ставка {delta:+d} ₽ ({bid_val} ₽) на {pick_reason}",
            )
        else:
            self._reply(sim_ts, "Нет активного заказа", desc="Нет доступных заказов для изменения ставки")

    def _handle_bid_recommended(self, cmd: DriverCommand, sim_ts: str) -> None:
        oid, resolved_slot, pick_reason = self._resolve_target_order()
        if oid and oid in self.orders_map:
            order = self.orders_map[oid]
            card = self.ctx.active_smart_notifs.get(oid) or next(
                (c for c in self.ctx.feed_cards if c.get("order_id") == oid), None
            )
            bid_val = None
            if card and card.get("recommended_bid"):
                bid_val = int(card["recommended_bid"])
            else:
                rec_num = _safe_float(order.get("recommended_price")) or _safe_float(order.get("passenger_price"))
                if rec_num is not None:
                    bid_val = int(round(rec_num))
            if bid_val is None:
                self._reply(sim_ts, "Ошибка данных заказа", desc=f"Некорректная цена у #{oid}")
                return
            self._complete_order_take(
                oid, resolved_slot, order, bid_val, "ставлю", "bid", sim_ts,
                desc=f"Рекомендованная ставка {bid_val} ₽ на {pick_reason}",
            )
        else:
            self._reply(sim_ts, "Нет активного заказа", desc="Нет доступных заказов для ставки")

    def _announce_selected_card(self, card: Dict[str, Any], sim_ts: str, desc: str) -> None:
        oid = int(card["order_id"])
        slot = int(card.get("slot", 1))
        self.ctx.active_order_id = oid
        self.ctx.active_order_score = float(card.get("score_hourly", 0.0))
        self.ctx.active_recommended_bid = int(card.get("recommended_bid") or card.get("price", 0))
        to_z = card.get("to_zone", "")
        z_str = f"зона {to_z}, " if to_z and to_z != "other" else ("область, " if to_z == "other" else "")
        pickup_m = float(card.get("pickup_m") or (float(card.get("pickup_km", 0.0)) * 1000.0))
        pk_str = format_pickup_for_tts(pickup_m)
        reply = f"№{slot}: {z_str}{card['price']} рублей, подача {pk_str}"
        self._reply(sim_ts, reply, order_id=oid, bid=self.ctx.active_recommended_bid, desc=desc)

    def _handle_select_order(self, cmd: DriverCommand, sim_ts: str) -> None:
        slot = int(cmd.value)
        card = self._find_card_by_slot(slot)
        if not card:
            self._reply(sim_ts, f"Заказа номер {slot} нет", desc=f"Слот {slot} не найден")
            return
        self._announce_selected_card(card, sim_ts, desc=f"Выбран слот №{slot}")

    def _handle_select_order_zone(self, cmd: DriverCommand, sim_ts: str) -> None:
        tz = _norm_zone(cmd.value)
        cards = self.get_ordered_visible_cards()
        match = next((c for c in cards if _norm_zone(c.get("to_zone", "")) == tz), None)
        if not match:
            self._reply(sim_ts, f"Заказов в зону {tz} нет", desc=f"Нет заказов в зону {tz}")
            return
        self._announce_selected_card(match, sim_ts, desc=f"Выбран заказ в зону {tz}")

    def _handle_next_order(self, cmd: DriverCommand, sim_ts: str) -> None:
        cards = self.get_ordered_visible_cards()
        if not cards:
            self._reply(sim_ts, "Заказов в ленте нет", desc="Пустая лента")
            return
        cur_idx = -1
        for i, c in enumerate(cards):
            if int(c["order_id"]) == self.ctx.active_order_id:
                cur_idx = i
                break
        nxt_card = cards[(cur_idx + 1) % len(cards)]
        self._announce_selected_card(nxt_card, sim_ts, desc="Переключение на следующий заказ")

    def _handle_prev_order(self, cmd: DriverCommand, sim_ts: str) -> None:
        cards = self.get_ordered_visible_cards()
        if not cards:
            self._reply(sim_ts, "Заказов в ленте нет", desc="Пустая лента")
            return
        cur_idx = 0
        for i, c in enumerate(cards):
            if int(c["order_id"]) == self.ctx.active_order_id:
                cur_idx = i
                break
        prev_card = cards[(cur_idx - 1) % len(cards)]
        self._announce_selected_card(prev_card, sim_ts, desc="Переключение на предыдущий заказ")

    def _handle_query_best_order(self, cmd: DriverCommand, sim_ts: str) -> None:
        cards = self.get_ordered_visible_cards()
        if not cards:
            self._reply(sim_ts, "Заказов в ленте нет", desc="Поиск лучшего заказа")
            return
        best = max(cards, key=lambda c: (bool(c.get("profitable", False)), float(c.get("score_hourly", 0.0)), int(c.get("price", 0))))
        self.ctx.active_order_id = int(best["order_id"])
        self.ctx.active_order_score = float(best.get("score_hourly", 0.0))
        self.ctx.active_recommended_bid = int(best.get("recommended_bid") or best.get("price", 0))
        slot = int(best.get("slot", 1))
        tz = best.get("to_zone", "")
        z_str = f"зона {tz}, " if tz else ""
        reply = f"Лучший №{slot}: {z_str}{best['price']} рублей, {best.get('score_hourly', 0)} в час"
        self._reply(sim_ts, reply, order_id=int(best["order_id"]), bid=self.ctx.active_recommended_bid, desc="Лучший заказ в ленте")

    def _handle_query_feed_count(self, cmd: DriverCommand, sim_ts: str) -> None:
        cards = self.get_ordered_visible_cards()
        if not cards:
            self._reply(sim_ts, "Лента сейчас пуста", desc="Обзор ленты")
            return
        prof = sum(1 for c in cards if c.get("profitable"))
        self._reply(sim_ts, f"В ленте {len(cards)}, выгодных {prof}", desc="Обзор ленты")

    def _compare_two_cards(self, c1: Dict[str, Any], c2: Dict[str, Any], sim_ts: str) -> None:
        s1 = int(c1.get("slot", 1))
        s2 = int(c2.get("slot", 2))
        r1 = int(c1.get("score_hourly", 0))
        r2 = int(c2.get("score_hourly", 0))
        winner, loser = (c1, c2) if r1 >= r2 else (c2, c1)
        w_slot = int(winner.get("slot", 1))
        w_rate = int(winner.get("score_hourly", 0))
        l_rate = int(loser.get("score_hourly", 0))
        self.ctx.active_order_id = int(winner["order_id"])
        self.ctx.active_order_score = float(w_rate)
        self.ctx.active_recommended_bid = int(winner.get("recommended_bid") or winner.get("price", 0))
        reply = f"Лучше №{w_slot}: {w_rate} против {l_rate} в час"
        self._reply(sim_ts, reply, order_id=int(winner["order_id"]), desc=f"Сравнение №{s1} и №{s2}")

    def _handle_compare_orders(self, cmd: DriverCommand, sim_ts: str) -> None:
        cards = self.get_ordered_visible_cards()
        if len(cards) < 2:
            self._reply(sim_ts, "Нужно минимум два заказа для сравнения", desc="Сравнение заказов")
            return
        self._compare_two_cards(cards[0], cards[1], sim_ts)

    def _handle_compare_slots(self, cmd: DriverCommand, sim_ts: str) -> None:
        a, b = cmd.value
        c1 = self._find_card_by_slot(int(a))
        c2 = self._find_card_by_slot(int(b))
        if not c1 or not c2:
            self._reply(sim_ts, f"Нет заказов {a} и {b}", desc="Сравнение слотов")
            return
        self._compare_two_cards(c1, c2, sim_ts)

    def _announce_next_profitable_after_skip(self, sim_ts: str) -> bool:
        """Сразу озвучивает следующий выгодный неозвученный заказ на экране, если он есть."""
        if self.engine.state.quiet:
            return False

        announced = self.engine.state.announced_orders
        cards = self.get_ordered_visible_cards()
        candidates = [c for c in cards if c.get("profitable") and int(c["order_id"]) not in announced]
        if not candidates:
            return False

        best = max(candidates, key=lambda c: (float(c.get("score_hourly", 0.0)), int(c.get("price", 0))))
        next_oid = int(best["order_id"])
        pax_price = int(best.get("price", 0))
        bid = int(best.get("recommended_bid") or pax_price)
        pickup_m = float(best.get("pickup_m") or (float(best.get("pickup_km", 0.0)) * 1000.0))
        pickup_phrase = format_pickup_for_tts(pickup_m)
        to_zone = _norm_zone(best.get("to_zone", ""))
        zone_prefix = "Область, " if to_zone == "other" else (f"Зона {to_zone}, " if to_zone else "")

        if bid == pax_price:
            phrase = f"{zone_prefix}{pax_price} рублей, подача {pickup_phrase}, бери"
        else:
            phrase = f"{zone_prefix}{pax_price} рублей, подача {pickup_phrase}, ставь {bid}"

        self.engine.mark_announced(next_oid, self.ctx.current_sim_ts)
        self.ctx.active_order_id = next_oid
        self.ctx.active_order_score = float(best.get("score_hourly", 0.0))
        self.ctx.active_recommended_bid = bid

        self._reply(
            sim_ts,
            phrase,
            action="recommend",
            order_id=next_oid,
            bid=bid,
            desc=f"Следующий выгодный заказ #{next_oid} ({best.get('score_hourly', 0)} ₽/ч)",
        )
        return True

    def _handle_skip(self, cmd: DriverCommand, sim_ts: str) -> None:
        oid, _, pick_reason = self._resolve_target_order()
        if oid:
            self._close_order(oid)
        if not self._announce_next_profitable_after_skip(sim_ts):
            self._reply(sim_ts, "Пропускаю", order_id=oid, desc=f"Пропущен {pick_reason}")

    def _handle_skip_slot(self, cmd: DriverCommand, sim_ts: str) -> None:
        slot = int(cmd.value)
        oid, _, pick_reason = self._resolve_target_order(slot=slot)
        if oid:
            self._close_order(oid)
            self._reply(sim_ts, f"Пропустил заказ {slot}", order_id=oid, desc=f"Пропущен {pick_reason}")
        else:
            self._reply(sim_ts, f"Заказа номер {slot} нет", desc=pick_reason)

    def _handle_repeat_order(self, cmd: DriverCommand, sim_ts: str) -> None:
        oid, slot, _ = self._resolve_target_order()
        if not oid or oid not in self.orders_map:
            self._reply(sim_ts, "Активных заказов нет", desc="Повтор заказа")
            return
        card = next((c for c in self.get_ordered_visible_cards() if int(c["order_id"]) == oid), None)
        if not card:
            self._reply(sim_ts, "Активных заказов нет", desc="Повтор заказа")
            return
        self._announce_selected_card(card, sim_ts, desc=f"Повтор заказа №{slot} (#{oid})")

    def _handle_query_bid(self, cmd: DriverCommand, sim_ts: str) -> None:
        oid, slot, _ = self._resolve_target_order()
        if not oid or oid not in self.orders_map:
            self._reply(sim_ts, "Активных заказов нет", desc="Запрос ставки")
            return
        card = next((c for c in self.get_ordered_visible_cards() if int(c["order_id"]) == oid), None)
        if not card:
            self._reply(sim_ts, "Активных заказов нет", desc="Запрос ставки")
            return
        pax_price = int(card.get("price", 0))
        rec_bid = int(card.get("recommended_bid") or pax_price)
        if rec_bid > pax_price:
            reply = f"На №{slot} советую ставить {rec_bid}"
        else:
            reply = f"№{slot} бери за {pax_price} рублей"
        self._reply(sim_ts, reply, order_id=oid, bid=rec_bid, desc=f"Подсказка ставки для #{oid}")

    def _handle_query_my_orders(self, cmd: DriverCommand, sim_ts: str) -> None:
        active_list = self._get_active_my_orders()
        if not active_list:
            self._reply(sim_ts, "Взятых заказов сейчас нет", desc="Запрос моих заказов")
            return
        cur = next((o for o in active_list if o.get("status") == "in_progress"), active_list[0])
        tz = cur.get("to_zone") or cur["order_id"]
        reply = f"Активных заказов {len(active_list)}, текущий в зону {tz}"
        self._reply(sim_ts, reply, order_id=int(cur["order_id"]), desc="Список моих заказов")

    def _handle_complete_order(self, cmd: DriverCommand, sim_ts: str) -> None:
        ok, msg = self.complete_my_order(sim_ts=sim_ts)
        if not ok:
            self._reply(sim_ts, msg, desc="Завершение заказа")

    def _handle_complete_order_slot(self, cmd: DriverCommand, sim_ts: str) -> None:
        ok, msg = self.complete_my_order(slot=int(cmd.value), sim_ts=sim_ts)
        if not ok:
            self._reply(sim_ts, msg, desc="Завершение заказа по номеру")

    def _handle_cancel_order(self, cmd: DriverCommand, sim_ts: str) -> None:
        ok, msg = self.cancel_my_order(sim_ts=sim_ts)
        if not ok:
            self._reply(sim_ts, msg, desc="Отмена заказа")

    def _handle_cancel_order_slot(self, cmd: DriverCommand, sim_ts: str) -> None:
        ok, msg = self.cancel_my_order(slot=int(cmd.value), sim_ts=sim_ts)
        if not ok:
            self._reply(sim_ts, msg, desc="Отмена заказа по номеру")

    def _handle_switch_my_order(self, cmd: DriverCommand, sim_ts: str) -> None:
        ok, msg = self.activate_my_order(slot=int(cmd.value), sim_ts=sim_ts)
        if not ok:
            self._reply(sim_ts, msg, desc="Переключение взятого заказа")

    def _handle_query_missed(self, cmd: DriverCommand, sim_ts: str) -> None:
        hidden_cnt = len(self.ctx.hidden_orders)
        bm = self.ctx.best_missed_order
        if bm is not None:
            reply = f"Скрыто {hidden_cnt}, лучший упущенный {bm['price']} рублей"
        elif hidden_cnt > 0:
            last_h = self.ctx.hidden_orders[-1]
            reply = f"Скрыто {hidden_cnt}, последний за {last_h['price']} рублей"
        else:
            reply = "Пропущенных заказов пока нет"
        self._reply(sim_ts, reply, desc="Сводка по скрытым заказам")

    def _handle_set_filters(self, cmd: DriverCommand, sim_ts: str) -> None:
        parts: List[str] = []
        val = cmd.value if isinstance(cmd.value, dict) else {}
        if "min_price" in val:
            parts.append(f"от {val['min_price']}")
        if "min_hourly" in val:
            parts.append(f"{val['min_hourly']} в час")
        if "max_pickup_km" in val:
            parts.append(f"подача до {val['max_pickup_km']:g} км")
        if "min_trip_km" in val:
            parts.append(f"поездка от {val['min_trip_km']:g} км")
        if "max_trip_km" in val:
            parts.append(f"поездка до {val['max_trip_km']:g} км")
        if "target_zone" in val:
            parts.append(f"в зону {val['target_zone']}")
        if val.get("excluded_zones"):
            parts.append("зоны скрыты")
        if val.get("unexclude_zones"):
            parts.append("зоны возвращены")
        if val.get("exclude_outside_city") is True:
            parts.append("без области")
        elif val.get("exclude_outside_city") is False:
            parts.append("с областью")
        reply = "Фильтр: " + ", ".join(parts[:3]) if parts else "Фильтры обновлены"
        self._reply(sim_ts, reply, desc=f"Составной фильтр={val}")

    def _handle_set_min_price(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, f"Фильтр от {cmd.value} рублей", desc=f"min_price={self.engine.state.min_price} ₽")

    def _handle_set_min_hourly(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, f"Порог от {cmd.value} в час", desc=f"min_hourly={self.engine.state.min_hourly} ₽/ч")

    def _handle_set_max_dist(self, cmd: DriverCommand, sim_ts: str) -> None:
        dist_str = format_pickup_for_tts(float(cmd.value) * 1000.0)
        self._reply(sim_ts, f"Подача до {dist_str}", desc=f"max_pickup_km={self.engine.state.max_pickup_km} км")

    def _handle_set_min_trip_km(self, cmd: DriverCommand, sim_ts: str) -> None:
        dist_str = format_pickup_for_tts(float(cmd.value) * 1000.0)
        self._reply(sim_ts, f"Поездка от {dist_str}", desc=f"min_trip_km={self.engine.state.min_trip_km} км")

    def _handle_set_max_trip_km(self, cmd: DriverCommand, sim_ts: str) -> None:
        dist_str = format_pickup_for_tts(float(cmd.value) * 1000.0)
        self._reply(sim_ts, f"Поездка до {dist_str}", desc=f"max_trip_km={self.engine.state.max_trip_km} км")

    def _handle_set_target_zone(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, f"Ищу заказы в зону {cmd.value}", desc=f"target_zone={self.engine.state.target_zone}")

    def _handle_reset_target_zone(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Направление сброшено", desc="target_zone=None")

    def _handle_exclude_outside_city(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Заказы в область скрыты", desc="exclude_outside_city=True")

    def _handle_allow_outside_city(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Заказы в область возвращены", desc="exclude_outside_city=False")

    def _handle_exclude_zone(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(
            sim_ts,
            f"Исключил зону {cmd.value}",
            desc=f"Исключённые зоны={sorted(self.engine.state.excluded_zones)}",
        )

    def _handle_unexclude_zone(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(
            sim_ts,
            f"Вернул зону {cmd.value}",
            desc=f"Исключённые зоны={sorted(self.engine.state.excluded_zones)}",
        )

    def _handle_reset_price_filter(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Фильтр по цене сброшен", desc="min_price=0")

    def _handle_reset_dist_filter(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Ограничение подачи сброшено", desc="max_pickup_km=30.0")

    def _handle_reset_hourly_filter(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Порог в час сброшен", desc="min_hourly=0")

    def _handle_reset_trip_filter(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Фильтр длины поездки сброшен", desc="min/max_trip_km=0")

    def _handle_reset_zones_filter(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Все зоны возвращены", desc="excluded_zones=[]")

    def _handle_reset_filters(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Все фильтры сброшены", desc="Сброшены все фильтры")

    def _handle_query_filters(self, cmd: DriverCommand, sim_ts: str) -> None:
        st = self.engine.state
        parts: List[str] = []
        if st.min_price > 0:
            parts.append(f"от {st.min_price}")
        if st.min_hourly > 0:
            parts.append(f"{st.min_hourly} в час")
        if st.max_pickup_km < 30.0:
            parts.append(f"подача до {st.max_pickup_km:g} км")
        if st.min_trip_km > 0:
            parts.append(f"путь от {st.min_trip_km:g} км")
        if st.max_trip_km > 0:
            parts.append(f"путь до {st.max_trip_km:g} км")
        if st.target_zone:
            parts.append(f"в зону {st.target_zone}")
        if st.exclude_outside_city:
            parts.append("без области")
        if st.excluded_zones:
            parts.append(f"скрыто зон {len(st.excluded_zones)}")
        if parts:
            reply = "Фильтры: " + ", ".join(parts[:3])
        else:
            reply = f"Фильтров нет, скрыто {len(self.ctx.hidden_orders)}"
        self._reply(sim_ts, reply, desc="Запрос активных фильтров")

    def _handle_set_goal(self, cmd: DriverCommand, sim_ts: str) -> None:
        goal = self.engine.state.shift_goal
        rem = max(0, goal - self.engine.state.earnings)
        if rem == 0:
            reply = f"Цель {goal} уже достигнута"
        else:
            reply = f"Цель {goal} рублей, осталось {rem}"
        self._reply(sim_ts, reply, desc=f"shift_goal={goal} ₽")

    def _handle_query_goal(self, cmd: DriverCommand, sim_ts: str) -> None:
        st = self.engine.state
        if st.shift_goal <= 0:
            self._reply(sim_ts, "Цель на смену не задана", desc="Запрос цели")
            return
        rem = max(0, st.shift_goal - st.earnings)
        pct = min(100, int(round(st.earnings * 100.0 / st.shift_goal)))
        if rem == 0:
            reply = f"Цель {st.shift_goal} выполнена, в кассе {st.earnings}"
        else:
            reply = f"Выполнено {pct} процентов, осталось {rem} рублей"
        self._reply(sim_ts, reply, desc="Прогресс цели")

    def _handle_reset_goal(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Цель сброшена", desc="shift_goal=0")

    def _handle_add_expense(self, cmd: DriverCommand, sim_ts: str) -> None:
        st = self.engine.state
        net = st.earnings - st.expenses
        self._reply(sim_ts, f"Расход {cmd.value} учтён, чистыми {net}", desc=f"expenses={st.expenses} ₽, net={net} ₽")

    def _handle_query_net_profit(self, cmd: DriverCommand, sim_ts: str) -> None:
        st = self.engine.state
        net = st.earnings - st.expenses
        self._reply(sim_ts, f"Чистыми {net} рублей, расходы {st.expenses}", desc="Чистая прибыль")

    def _handle_query_zone_info(self, cmd: DriverCommand, sim_ts: str) -> None:
        z = _norm_zone(cmd.value)
        demand = self.engine.get_zone_demand_level(z, current_ts=self.ctx.current_sim_ts)
        if demand is None:
            reply = f"Данных по зоне {z} нет"
        elif demand >= 1.2:
            reply = f"В зоне {z} высокий спрос"
        elif demand >= 0.6:
            reply = f"В зоне {z} средний спрос"
        else:
            reply = f"В зоне {z} сейчас тихо"
        self._reply(sim_ts, reply, desc=f"Спрос зоны {z}={demand}")

    def _handle_query_hourly_rate(self, cmd: DriverCommand, sim_ts: str) -> None:
        summary = self.build_shift_summary()
        self._reply(sim_ts, f"Темп {summary['hourly_rate']} рублей в час", desc="Доходность в час")

    def _handle_sim_control(self, action: str, sim_ts: str) -> None:
        if self.sim_control is None:
            self._reply(sim_ts, "Управление лентой недоступно", desc=f"sim_control={action}")
            return
        reply = self.sim_control(action)
        self._reply(sim_ts, reply, desc=f"sim_control={action}")

    def _handle_passenger_in(self, cmd: DriverCommand, sim_ts: str) -> None:
        if hasattr(self.tts, "stop"):
            self.tts.stop()
        self._reply(sim_ts, "Тихий режим включён", desc="Звук отключён", force_audio=False)

    def _handle_passenger_out(self, cmd: DriverCommand, sim_ts: str) -> None:
        active_list = self._get_active_my_orders()
        if active_list:
            self.complete_my_order(sim_ts=sim_ts)
            return
        self.ctx.ride_end_sim_ts = None
        self._reply(sim_ts, "Снова на линии", desc="Тихий режим выключен")

    def _handle_take_break(self, cmd: DriverCommand, sim_ts: str) -> None:
        self.ctx.ride_end_sim_ts = None
        if hasattr(self.tts, "stop"):
            self.tts.stop()
        self._reply(sim_ts, "Отдыхайте, тихий режим", desc="Пауза на отдых", force_audio=False)

    def _handle_end_shift(self, cmd: DriverCommand, sim_ts: str) -> None:
        summary = self.build_shift_summary()
        self.ctx.shift_summary = summary
        reply = f"Итог: {summary['rides_count']} поездок, {summary['earnings']} рублей"
        self._reply(sim_ts, reply, desc="Разбор смены")

    def _handle_query_earnings(self, cmd: DriverCommand, sim_ts: str) -> None:
        state = self.engine.state
        self._reply(sim_ts, f"Заработано {state.earnings} рублей, поездок {state.rides_count}", desc="Запрос заработка")

    def _handle_query_demand(self, cmd: DriverCommand, sim_ts: str) -> None:
        cur_z = _norm_zone(self.engine.state.current_zone)
        best_zone, dist_km = self.engine.recommend_best_zone(
            cur_z,
            current_ts=self.ctx.current_sim_ts,
        )
        if best_zone and cur_z and str(best_zone) == cur_z:
            reply = f"В вашей зоне {best_zone} высокий спрос"
        elif best_zone and dist_km is not None and dist_km > 0:
            dist_str = format_pickup_for_tts(dist_km * 1000.0)
            reply = f"Зона {best_zone}, {dist_str}, спрос высокий"
        elif best_zone:
            reply = f"Высокий спрос в зоне {best_zone}"
        else:
            reply = "Больше заказов сейчас в центре"
        self._reply(sim_ts, reply, desc="Подсказка по спросу")

    def _handle_query_stats(self, cmd: DriverCommand, sim_ts: str) -> None:
        summary = self.build_shift_summary()
        self._reply(
            sim_ts,
            f"На линии {summary['shift_minutes']} мин, поездок {summary['rides_count']}",
            desc="Статистика смены",
        )

    def _resolve_passenger_order(self, order_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
        active_list = self._get_active_my_orders()
        if not active_list:
            return None
        if order_id is not None:
            return next((o for o in active_list if int(o["order_id"]) == int(order_id)), None)
        return next((o for o in active_list if o.get("status") == "in_progress"), active_list[0])

    @staticmethod
    def _format_minutes_ru(minutes: int) -> str:
        m = int(minutes)
        if m % 10 == 1 and m % 100 != 11:
            return f"{m} минуту"
        if m % 10 in (2, 3, 4) and m % 100 not in (12, 13, 14):
            return f"{m} минуты"
        return f"{m} минут"

    def call_passenger(self, order_id: Optional[int] = None, sim_ts: Optional[str] = None) -> Tuple[bool, str]:
        """Инициирует звонок пассажиру по активному заказу."""
        ts_str = sim_ts or self.ctx.sim_ts_str()
        target = self._resolve_passenger_order(order_id=order_id)
        if target is None:
            msg = "Нет активного заказа для звонка"
            self._reply(ts_str, msg, desc="Звонок пассажиру")
            return False, msg

        oid = int(target["order_id"])
        self.ctx.active_call = {
            "order_id": oid,
            "from_zone": target.get("from_zone", ""),
            "to_zone": target.get("to_zone", ""),
            "started_ts": ts_str,
            "status": "active",
        }
        self.ctx.passenger_messages.append({
            "ts": ts_str,
            "order_id": oid,
            "kind": "call",
            "sender": "driver",
            "text": f"Исходящий звонок пассажиру (заказ #{oid})",
            "status": "active",
        })
        if len(self.ctx.passenger_messages) > 60:
            self.ctx.passenger_messages.pop(0)

        msg = "Звоню пассажиру"
        self._reply(ts_str, msg, order_id=oid, desc=f"Звонок пассажиру по #{oid}")
        return True, msg

    def end_passenger_call(self, sim_ts: Optional[str] = None) -> Tuple[bool, str]:
        """Завершает текущий звонок с пассажиром."""
        ts_str = sim_ts or self.ctx.sim_ts_str()
        if not self.ctx.active_call:
            msg = "Активного звонка нет"
            self._reply(ts_str, msg, desc="Завершение звонка")
            return False, msg

        oid = int(self.ctx.active_call["order_id"])
        self.ctx.active_call = None
        self.ctx.passenger_messages.append({
            "ts": ts_str,
            "order_id": oid,
            "kind": "call_end",
            "sender": "driver",
            "text": f"Звонок завершён (заказ #{oid})",
            "status": "ended",
        })
        if len(self.ctx.passenger_messages) > 60:
            self.ctx.passenger_messages.pop(0)

        msg = "Звонок завершён"
        self._reply(ts_str, msg, order_id=oid, desc=f"Звонок завершён по #{oid}")
        return True, msg

    def message_passenger(
        self,
        text: str,
        order_id: Optional[int] = None,
        sim_ts: Optional[str] = None,
        short_label: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Отправляет текстовое сообщение пассажиру по активному заказу."""
        ts_str = sim_ts or self.ctx.sim_ts_str()
        clean_body = " ".join(str(text or "").split()).strip()
        if not clean_body:
            return False, "Пустое сообщение"

        target = self._resolve_passenger_order(order_id=order_id)
        if target is None:
            msg = "Нет активного заказа для сообщения"
            self._reply(ts_str, msg, desc="Сообщение пассажиру")
            return False, msg

        oid = int(target["order_id"])
        self.ctx.passenger_messages.append({
            "ts": ts_str,
            "order_id": oid,
            "kind": "message",
            "sender": "driver",
            "text": clean_body,
            "status": "sent",
        })
        if len(self.ctx.passenger_messages) > 60:
            self.ctx.passenger_messages.pop(0)

        if short_label:
            reply = f"Отправил: {short_label}"
        elif len(clean_body.split()) <= 5:
            reply = f"Отправил: {clean_body}"
        else:
            reply = "Сообщение отправлено пассажиру"

        self._reply(ts_str, reply, order_id=oid, desc=f"Пассажиру #{oid}: '{clean_body}'")
        return True, reply

    def _handle_call_passenger(self, cmd: DriverCommand, sim_ts: str) -> None:
        self.call_passenger(sim_ts=sim_ts)

    def _handle_end_call(self, cmd: DriverCommand, sim_ts: str) -> None:
        self.end_passenger_call(sim_ts=sim_ts)

    def _handle_msg_arrived(self, cmd: DriverCommand, sim_ts: str) -> None:
        self.message_passenger("Я на месте, жду вас", sim_ts=sim_ts, short_label="я на месте")

    def _handle_msg_wait(self, cmd: DriverCommand, sim_ts: str) -> None:
        self.message_passenger("Подъехал, выходите пожалуйста", sim_ts=sim_ts, short_label="выходите")

    def _handle_msg_where(self, cmd: DriverCommand, sim_ts: str) -> None:
        self.message_passenger("Подскажите, где вас забрать?", sim_ts=sim_ts, short_label="где вы")

    def _handle_msg_eta(self, cmd: DriverCommand, sim_ts: str) -> None:
        mins = int(cmd.value)
        eta_str = self._format_minutes_ru(mins)
        self.message_passenger(f"Буду через {eta_str}", sim_ts=sim_ts, short_label=f"буду через {eta_str}")

    def _handle_msg_text(self, cmd: DriverCommand, sim_ts: str) -> None:
        self.message_passenger(str(cmd.value or ""), sim_ts=sim_ts)

    def _handle_open_passenger_chat(self, cmd: DriverCommand, sim_ts: str) -> None:
        target = self._resolve_passenger_order()
        if target is None:
            self._reply(sim_ts, "Нет активного заказа для связи", desc="Чат с пассажиром")
            return
        self._reply(
            sim_ts,
            "Диктуйте сообщение или скажите позвони",
            order_id=int(target["order_id"]),
            desc="Чат с пассажиром",
        )

    def _handle_help(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Выбор заказа, ставки, фильтры, цель, связь с пассажиром", desc="Справка по командам")
