from typing import Any, Callable, Dict, List, Optional, Tuple

from engine.decision import DecisionEngine, _norm_zone, _safe_float
from engine.formatters import format_pickup_for_tts
from models import DriverCommand, ShiftContext
from services.csv_logger import ShiftCsvLogger
from services.tts import FastLocalTTS


class VoiceCommandHandler:
    """Обрабатывает распознанные команды водителя, выбирает лучший заказ и подробно логирует в консоль."""

    ORDER_INTENTS = {"ACCEPT", "BID", "BID_DELTA", "BID_RECOMMENDED", "SKIP", "REPEAT_ORDER"}

    def __init__(
        self,
        engine: DecisionEngine,
        orders_map: Dict[int, dict],
        ctx: ShiftContext,
        tts: FastLocalTTS,
        logger: ShiftCsvLogger,
    ):
        self.engine = engine
        self.orders_map = orders_map
        self.ctx = ctx
        self.tts = tts
        self.logger = logger

        self._handlers: Dict[str, Callable[[DriverCommand, str], None]] = {
            "ACCEPT": self._handle_accept,
            "BID": self._handle_bid,
            "BID_DELTA": self._handle_bid_delta,
            "BID_RECOMMENDED": self._handle_bid_recommended,
            "SKIP": self._handle_skip,
            "REPEAT_ORDER": self._handle_repeat_order,
            "SET_FILTERS": self._handle_set_filters,
            "SET_MIN_PRICE": self._handle_set_min_price,
            "SET_MAX_DIST": self._handle_set_max_dist,
            "EXCLUDE_ZONE": self._handle_exclude_zone,
            "RESET_FILTERS": self._handle_reset_filters,
            "QUERY_FILTERS": self._handle_query_filters,
            "PASSENGER_IN": self._handle_passenger_in,
            "PASSENGER_OUT": self._handle_passenger_out,
            "TAKE_BREAK": self._handle_take_break,
            "END_SHIFT": self._handle_end_shift,
            "QUERY_EARNINGS": self._handle_query_earnings,
            "QUERY_DEMAND": self._handle_query_demand,
            "QUERY_STATS": self._handle_query_stats,
            "WAKE_WORD_OFF": lambda cmd, ts: self._reply(ts, "Слушаю без имени", desc="Активация по имени выключена"),
            "WAKE_WORD_ON": lambda cmd, ts: self._reply(ts, "Откликаюсь на имя Драйви", desc="Активация по имени включена"),
        }

    def _push_ui_event(self, speaker: str, text: str, action: str, order_id: Optional[int] = None, bid: Optional[int] = None) -> None:
        self.ctx.event_log.append({
            "ts": self.ctx.sim_ts_str(),
            "speaker": speaker,
            "text": text,
            "action": action,
            "order_id": order_id,
            "bid": bid,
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
        allow_audio = force_audio or (not self.engine.state.quiet)
        real_ts = self.tts.speak(text, allow_audio=allow_audio)
        self.logger.log_assistant(sim_ts, text, real_ts, action=action, order_id=order_id, bid=bid)
        self._push_ui_event("assistant", text, action, order_id=order_id, bid=bid)
        mute_tag = "" if allow_audio else " [без звука]"
        info_suffix = f" ({desc})" if desc else ""
        print(f"🤖 [Ассистент -> {action}{mute_tag}] '{text}'{info_suffix}")

    def _resolve_target_order(self) -> Tuple[Optional[int], str]:
        """
        Выбирает заказ для команды ('бери', 'ставь', 'пропусти') по строгому приоритету:
        1. Активный рекомендованный заказ, если он всё ещё виден на экране и не закрыт.
        2. Самый выгодный заказ (максимальный score_hourly ₽/ч) среди всех текущих смарт-уведомлений и карточек ленты.
        """
        closed = self.engine.state.closed_orders

        visible_candidates: Dict[int, Dict[str, Any]] = {}
        for oid, card in self.ctx.active_smart_notifs.items():
            if oid in self.orders_map and oid not in closed:
                visible_candidates[oid] = card
        for card in self.ctx.feed_cards:
            oid = card.get("order_id")
            if oid in self.orders_map and oid not in closed and oid not in visible_candidates:
                visible_candidates[oid] = card

        active_oid = self.ctx.active_order_id
        if active_oid and active_oid in visible_candidates:
            c = visible_candidates[active_oid]
            return active_oid, f"активный рекомендованный #{active_oid} ({c.get('price')} ₽, {c.get('score_hourly', 0)} ₽/ч)"

        if visible_candidates:
            best_card = max(
                visible_candidates.values(),
                key=lambda c: (bool(c.get("profitable", False)), float(c.get("score_hourly", 0.0)), int(c.get("price", 0))),
            )
            best_oid = int(best_card["order_id"])
            return (
                best_oid,
                f"лучший на экране #{best_oid} из {len(visible_candidates)} "
                f"({best_card.get('price')} ₽, {best_card.get('score_hourly', 0)} ₽/ч)",
            )

        return None, "нет доступных заказов на экране"

    def _close_order(self, oid: int) -> None:
        self.engine.state.closed_orders.add(oid)
        self.engine.state.announced_orders.add(oid)
        self.ctx.active_smart_notifs.pop(oid, None)
        self.ctx.feed_cards = [c for c in self.ctx.feed_cards if c.get("order_id") != oid]
        if self.ctx.active_order_id == oid:
            self.ctx.active_order_id = None
            self.ctx.active_order_score = 0.0
            self.ctx.active_recommended_bid = None

    def handle(self, cmd: DriverCommand) -> None:
        sim_ts = self.ctx.sim_ts_str()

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
        if cmd.intent in self.ORDER_INTENTS:
            target_oid, _ = self._resolve_target_order()

        driver_bid: Optional[int] = None
        if cmd.intent == "BID" and isinstance(cmd.value, (int, float)):
            driver_bid = int(cmd.value)
        elif cmd.intent == "BID_DELTA" and target_oid and target_oid in self.orders_map and isinstance(cmd.value, (int, float)):
            base_p = _safe_float(self.orders_map[target_oid].get("passenger_price"))
            if base_p is not None:
                driver_bid = int(round(base_p)) + int(cmd.value)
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

        self.engine.apply_command(cmd)

        handler = self._handlers.get(cmd.intent)
        if handler:
            handler(cmd, sim_ts)
        else:
            self._reply(sim_ts, "Команда выполнена", desc=f"Необработанный интент {cmd.intent}")

    def build_order_taken_reply(self, action_prefix: str, to_zone: str) -> str:
        """Формирует короткую рекомендацию (< 12 слов) после получения заказа перед уходом в тихий режим."""
        tz = _norm_zone(to_zone)
        demand = self.engine.get_zone_demand_level(tz, current_ts=self.ctx.current_sim_ts)
        if tz and tz.isdigit() and demand is not None and demand >= 0.8:
            return f"{action_prefix}, в зоне {tz} спрос, тихий режим"
        best_zone, _ = self.engine.recommend_best_zone(
            current_zone=tz or self.engine.state.current_zone,
            current_ts=self.ctx.current_sim_ts,
        )
        if best_zone and str(best_zone) != tz:
            return f"{action_prefix}, потом в зону {best_zone}, тихий режим"
        return f"{action_prefix}, включаю тихий режим"

    def _complete_order_take(self, oid: int, order: dict, price: int, action_prefix: str, sim_ts: str, desc: str) -> None:
        was_quiet = self.engine.state.quiet
        self.engine.state.earnings += price
        self.engine.state.rides_count += 1
        self.engine.state.last_ride_ts = self.ctx.current_sim_ts
        to_z = _norm_zone(order.get("to_zone", ""))
        if to_z:
            self.engine.state.current_zone = to_z
        self._close_order(oid)
        reply = self.build_order_taken_reply(action_prefix, to_z)
        self.engine.set_quiet(True)
        self._reply(
            sim_ts,
            reply,
            order_id=oid,
            bid=price,
            desc=f"{desc}; авто-тихий режим ВКЛ",
            force_audio=not was_quiet,
        )

    def _handle_accept(self, cmd: DriverCommand, sim_ts: str) -> None:
        oid, pick_reason = self._resolve_target_order()
        if oid and oid in self.orders_map:
            order = self.orders_map[oid]
            pax_num = _safe_float(order.get("passenger_price"))
            if pax_num is None:
                self._reply(sim_ts, "Ошибка данных заказа", desc=f"Некорректная цена у #{oid}")
                return
            price = int(round(pax_num))
            self._complete_order_take(
                oid, order, price, f"Беру за {price} рублей", sim_ts,
                desc=f"Выбран {pick_reason}; выручка={self.engine.state.earnings + price} ₽",
            )
        else:
            self._reply(sim_ts, "Нет активного заказа", desc="Нет доступных заказов для принятия")

    def _handle_bid(self, cmd: DriverCommand, sim_ts: str) -> None:
        bid_val = int(cmd.value)
        oid, pick_reason = self._resolve_target_order()
        if oid and oid in self.orders_map:
            order = self.orders_map[oid]
            self._complete_order_take(
                oid, order, bid_val, f"Ставлю {bid_val} рублей", sim_ts,
                desc=f"Ставка {bid_val} ₽ на {pick_reason}",
            )
        else:
            self._reply(sim_ts, "Нет активного заказа", desc="Нет доступных заказов для ставки")

    def _handle_bid_delta(self, cmd: DriverCommand, sim_ts: str) -> None:
        delta = int(cmd.value)
        oid, pick_reason = self._resolve_target_order()
        if oid and oid in self.orders_map:
            order = self.orders_map[oid]
            pax_num = _safe_float(order.get("passenger_price"))
            if pax_num is None:
                self._reply(sim_ts, "Ошибка данных заказа", desc=f"Некорректная цена у #{oid}")
                return
            bid_val = int(round(pax_num)) + delta
            self._complete_order_take(
                oid, order, bid_val, f"Ставлю {bid_val} рублей", sim_ts,
                desc=f"Ставка +{delta} ₽ ({bid_val} ₽) на {pick_reason}",
            )
        else:
            self._reply(sim_ts, "Нет активного заказа", desc="Нет доступных заказов для надбавки")

    def _handle_bid_recommended(self, cmd: DriverCommand, sim_ts: str) -> None:
        oid, pick_reason = self._resolve_target_order()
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
                oid, order, bid_val, f"Ставлю {bid_val} рублей", sim_ts,
                desc=f"Рекомендованная ставка {bid_val} ₽ на {pick_reason}",
            )
        else:
            self._reply(sim_ts, "Нет активного заказа", desc="Нет доступных заказов для ставки")

    def _handle_skip(self, cmd: DriverCommand, sim_ts: str) -> None:
        oid, pick_reason = self._resolve_target_order()
        if oid:
            self._close_order(oid)
        self._reply(sim_ts, "Пропускаю", order_id=oid, desc=f"Пропущен {pick_reason}")

    def _handle_repeat_order(self, cmd: DriverCommand, sim_ts: str) -> None:
        oid, _ = self._resolve_target_order()
        if not oid or oid not in self.orders_map:
            self._reply(sim_ts, "Активных заказов нет", desc="Повтор заказа")
            return
        card = self.ctx.active_smart_notifs.get(oid) or next((c for c in self.ctx.feed_cards if c.get("order_id") == oid), None)
        if not card:
            self._reply(sim_ts, "Активных заказов нет", desc="Повтор заказа")
            return
        dist_str = format_pickup_for_tts(float(card.get("pickup_km", 0)) * 1000.0)
        to_z = card.get("to_zone", "")
        zone_part = "Область, " if to_z == "other" else (f"Зона {to_z}, " if to_z else "")
        self._reply(
            sim_ts,
            f"{zone_part}{card['price']} рублей, подача {dist_str}",
            order_id=oid,
            bid=card.get("recommended_bid"),
            desc=f"Повтор заказа #{oid}",
        )

    def _handle_set_filters(self, cmd: DriverCommand, sim_ts: str) -> None:
        parts: List[str] = []
        val = cmd.value if isinstance(cmd.value, dict) else {}
        if "min_price" in val:
            parts.append(f"от {val['min_price']} рублей")
        if "max_pickup_km" in val:
            parts.append(f"до {format_pickup_for_tts(float(val['max_pickup_km']) * 1000.0)}")
        if val.get("excluded_zones"):
            parts.append("зоны исключены")
        reply = "Фильтр: " + ", ".join(parts) if parts else "Фильтры обновлены"
        self._reply(sim_ts, reply, desc=f"Составной фильтр={val}")

    def _handle_set_min_price(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, f"Фильтр от {cmd.value} рублей", desc=f"min_price={self.engine.state.min_price} ₽")

    def _handle_set_max_dist(self, cmd: DriverCommand, sim_ts: str) -> None:
        dist_str = format_pickup_for_tts(float(cmd.value) * 1000.0)
        self._reply(sim_ts, f"Подача до {dist_str}", desc=f"max_pickup_km={self.engine.state.max_pickup_km} км")

    def _handle_exclude_zone(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(
            sim_ts,
            f"Исключил зону {cmd.value}",
            desc=f"Исключённые зоны={sorted(self.engine.state.excluded_zones)}",
        )

    def _handle_reset_filters(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Все фильтры сброшены", desc="Сброшены мин. цена, радиус и стоп-лист зон")

    def _handle_query_filters(self, cmd: DriverCommand, sim_ts: str) -> None:
        st = self.engine.state
        parts: List[str] = []
        if st.min_price > 0:
            parts.append(f"от {st.min_price} рублей")
        if st.max_pickup_km < 30.0:
            parts.append(f"до {format_pickup_for_tts(st.max_pickup_km * 1000.0)}")
        if st.excluded_zones:
            parts.append(f"скрыто зон {len(st.excluded_zones)}")
        if parts:
            reply = "Фильтры: " + ", ".join(parts)
        else:
            reply = f"Фильтров нет, скрыто {len(self.ctx.hidden_orders)} слабых заказов"
        self._reply(sim_ts, reply, desc="Запрос активных фильтров и скрытых заказов")

    def _handle_passenger_in(self, cmd: DriverCommand, sim_ts: str) -> None:
        if hasattr(self.tts, "stop"):
            self.tts.stop()
        self._reply(sim_ts, "Тихий режим включён", desc="Звук отключён (пассажир в салоне)", force_audio=False)

    def _handle_passenger_out(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Снова на линии", desc="Тихий режим выключен, заказы снова озвучиваются")

    def _handle_take_break(self, cmd: DriverCommand, sim_ts: str) -> None:
        if hasattr(self.tts, "stop"):
            self.tts.stop()
        self._reply(sim_ts, "Отдыхайте, включил тихий режим", desc="Пауза на отдых (без звука)", force_audio=False)

    def _handle_end_shift(self, cmd: DriverCommand, sim_ts: str) -> None:
        st = self.engine.state
        mins = max(0, int((self.ctx.current_sim_ts - self.ctx.shift_start_ts).total_seconds() // 60))
        self._reply(sim_ts, f"Итог: {st.rides_count} поездок, {st.earnings} рублей, {mins} минут", desc="Разбор смены")

    def _handle_query_earnings(self, cmd: DriverCommand, sim_ts: str) -> None:
        state = self.engine.state
        self._reply(sim_ts, f"Заработано {state.earnings} рублей, поездок {state.rides_count}", desc="Запрос заработка")

    def _handle_query_demand(self, cmd: DriverCommand, sim_ts: str) -> None:
        best_zone, dist_km = self.engine.recommend_best_zone(
            self.engine.state.current_zone,
            current_ts=self.ctx.current_sim_ts,
        )
        if best_zone and dist_km is not None:
            dist_str = format_pickup_for_tts(dist_km * 1000.0)
            reply = f"Зона {best_zone}, {dist_str}, спрос высокий"
        elif best_zone:
            reply = f"Высокий спрос в зоне {best_zone}"
        else:
            reply = "Больше заказов сейчас в центре"
        self._reply(sim_ts, reply, desc="Подсказка по спросу")

    def _handle_query_stats(self, cmd: DriverCommand, sim_ts: str) -> None:
        mins = max(0, int((self.ctx.current_sim_ts - self.ctx.shift_start_ts).total_seconds() // 60))
        self._reply(sim_ts, f"На линии {mins} минут, поездок {self.engine.state.rides_count}", desc="Статистика смены")
