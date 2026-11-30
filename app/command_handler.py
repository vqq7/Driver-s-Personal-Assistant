from typing import Any, Callable, Dict, List, Optional, Tuple

from engine.decision import DecisionEngine
from models import DriverCommand, ShiftContext
from services.csv_logger import ShiftCsvLogger
from services.tts import FastLocalTTS


class VoiceCommandHandler:
    """Обрабатывает распознанные команды водителя, выбирает лучший заказ и подробно логирует в консоль."""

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
            "SKIP": self._handle_skip,
            "SET_MIN_PRICE": self._handle_set_min_price,
            "SET_MAX_DIST": self._handle_set_max_dist,
            "EXCLUDE_ZONE": self._handle_exclude_zone,
            "RESET_FILTERS": self._handle_reset_filters,
            "PASSENGER_IN": self._handle_passenger_in,
            "PASSENGER_OUT": self._handle_passenger_out,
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
    ) -> None:
        real_ts = self.tts.speak(text)
        self.logger.log_assistant(sim_ts, text, real_ts, action=action, order_id=order_id, bid=bid)
        self._push_ui_event("assistant", text, action, order_id=order_id, bid=bid)
        info_suffix = f" ({desc})" if desc else ""
        print(f"🤖 [Ассистент -> {action}] '{text}'{info_suffix}")

    def _resolve_target_order(self) -> Tuple[Optional[int], str]:
        """
        Выбирает заказ для команды ('бери', 'ставь', 'пропусти') по строгому приоритету:
        1. Активный рекомендованный заказ, если он всё ещё виден на экране и не закрыт.
        2. Самый выгодный заказ (максимальный score_hourly ₽/ч) среди всех текущих смарт-уведомлений и карточек ленты.
        """
        closed = self.engine.state.closed_orders

        # Собираем все актуальные видимые карточки с экрана (уведомления + лента)
        visible_candidates: Dict[int, Dict[str, Any]] = {}
        for oid, card in self.ctx.active_smart_notifs.items():
            if oid in self.orders_map and oid not in closed:
                visible_candidates[oid] = card
        for card in self.ctx.feed_cards:
            oid = card.get("order_id")
            if oid in self.orders_map and oid not in closed and oid not in visible_candidates:
                visible_candidates[oid] = card

        # 1. Если есть активный рекомендованный заказ и он всё ещё на экране — берём именно его
        active_oid = self.ctx.active_order_id
        if active_oid and active_oid in visible_candidates:
            c = visible_candidates[active_oid]
            return active_oid, f"активный рекомендованный #{active_oid} ({c.get('price')} ₽, {c.get('score_hourly', 0)} ₽/ч)"

        # 2. Иначе выбираем лучший по доходности (₽/ч) из всех видимых на экране прямо сейчас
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
        """Помечает заказ как обработанный (взятый/пропущенный), чтобы он больше не выбирался."""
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

        target_oid, _ = self._resolve_target_order()
        self.logger.log_driver(
            sim_ts=sim_ts,
            text=cmd.raw_text,
            driver_end_real_ts=cmd.driver_end_ts,
            order_id=target_oid,
            bid=cmd.value if cmd.intent == "BID" else None,
        )
        self._push_ui_event("driver", cmd.raw_text, "command", order_id=target_oid, bid=cmd.value if cmd.intent == "BID" else None)

        if not cmd.is_valid:
            reply = cmd.error_message or "Некорректное значение"
            print(f"❌ [Ошибка валидации: {cmd.error_code}] {reply}")
            self._reply(sim_ts, reply, desc=f"Ошибка: {cmd.error_code}")
            return

        self.engine.apply_command(cmd)

        handler = self._handlers.get(cmd.intent)
        if handler:
            handler(cmd, sim_ts)

    def _handle_accept(self, cmd: DriverCommand, sim_ts: str) -> None:
        oid, pick_reason = self._resolve_target_order()
        if oid and oid in self.orders_map:
            order = self.orders_map[oid]
            price = int(order["passenger_price"])
            self.engine.state.earnings += price
            self.engine.state.rides_count += 1
            self.engine.state.last_ride_ts = self.ctx.current_sim_ts
            self.engine.state.current_zone = str(order.get("to_zone", ""))
            self._close_order(oid)
            self._reply(
                sim_ts,
                f"Беру за {price} рублей",
                order_id=oid,
                bid=price,
                desc=f"Выбран {pick_reason}; выручка={self.engine.state.earnings} ₽",
            )
        else:
            self._reply(sim_ts, "Нет активного заказа", desc="Нет доступных заказов для принятия")

    def _handle_bid(self, cmd: DriverCommand, sim_ts: str) -> None:
        bid_val = int(cmd.value)
        oid, pick_reason = self._resolve_target_order()
        if oid and oid in self.orders_map:
            order = self.orders_map[oid]
            self.engine.state.earnings += bid_val
            self.engine.state.rides_count += 1
            self.engine.state.last_ride_ts = self.ctx.current_sim_ts
            self.engine.state.current_zone = str(order.get("to_zone", ""))
            self._close_order(oid)
            self._reply(
                sim_ts,
                f"Ставлю {bid_val} рублей",
                order_id=oid,
                bid=bid_val,
                desc=f"Ставка {bid_val} ₽ на {pick_reason}",
            )
        else:
            self._reply(sim_ts, "Нет активного заказа", desc="Нет доступных заказов для ставки")

    def _handle_skip(self, cmd: DriverCommand, sim_ts: str) -> None:
        oid, pick_reason = self._resolve_target_order()
        if oid:
            self._close_order(oid)
        self._reply(sim_ts, "Пропускаю", order_id=oid, desc=f"Пропущен {pick_reason}")

    def _handle_set_min_price(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, f"Фильтр от {cmd.value} рублей", desc=f"min_price={self.engine.state.min_price} ₽")

    def _handle_set_max_dist(self, cmd: DriverCommand, sim_ts: str) -> None:
        km_str = str(cmd.value).replace(".", ",")
        self._reply(sim_ts, f"Подача не дальше {km_str} километра", desc=f"max_pickup_km={self.engine.state.max_pickup_km} км")

    def _handle_exclude_zone(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(
            sim_ts,
            f"Исключил {cmd.value}",
            desc=f"Исключённые зоны={sorted(self.engine.state.excluded_zones)}, область={self.engine.state.exclude_outside_city}",
        )

    def _handle_reset_filters(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Все фильтры сброшены", desc="Сброшены мин. цена, радиус и стоп-лист зон")

    def _handle_passenger_in(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Тихий режим включён", desc="Озвучка новых заказов приостановлена (пассажир в салоне)")

    def _handle_passenger_out(self, cmd: DriverCommand, sim_ts: str) -> None:
        self._reply(sim_ts, "Снова на линии", desc="Тихий режим выключен, заказы снова озвучиваются")

    def _handle_query_earnings(self, cmd: DriverCommand, sim_ts: str) -> None:
        state = self.engine.state
        self._reply(sim_ts, f"Заработано {state.earnings} рублей, поездок {state.rides_count}", desc="Запрос заработка")

    def _handle_query_demand(self, cmd: DriverCommand, sim_ts: str) -> None:
        best_zone, dist_km = self.engine.recommend_best_zone(self.engine.state.current_zone)
        if best_zone and dist_km is not None:
            reply = f"В {dist_km:.1f} км зона {best_zone}, спрос высокий".replace(".", ",")
        elif best_zone:
            reply = f"Высокий спрос в зоне {best_zone}"
        else:
            reply = "Больше заказов сейчас в центре"
        self._reply(sim_ts, reply, desc="Подсказка по спросу")

    def _handle_query_stats(self, cmd: DriverCommand, sim_ts: str) -> None:
        mins = int((self.ctx.current_sim_ts - self.ctx.shift_start_ts).total_seconds() // 60)
        self._reply(sim_ts, f"На линии {mins} минут, поездок {self.engine.state.rides_count}", desc="Статистика смены")
