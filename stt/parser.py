import re
from typing import Any, Dict, List, Optional, Tuple

from models import DriverCommand, ValidationRules
from stt.matcher import FuzzyMatcher
from stt.templates import NUMERIC_TEMPLATES, TEXT_TEMPLATES


class CommandValidator:
    """Проверяет значения команды и формирует короткие сообщения об ошибках (< 12 слов)."""

    @staticmethod
    def validate(cmd: DriverCommand, rules: ValidationRules) -> DriverCommand:
        val = cmd.value

        if cmd.intent == "BID":
            if not isinstance(val, (int, float)) or not (rules.min_bid_rub <= val <= rules.max_bid_rub):
                cmd.is_valid = False
                cmd.error_code = "BID_OUT_OF_RANGE"
                cmd.error_message = f"Ставка от {rules.min_bid_rub} до {rules.max_bid_rub} рублей"

        elif cmd.intent == "BID_SLOT" and isinstance(val, dict):
            slot = val.get("slot")
            bid = val.get("bid")
            if not isinstance(slot, int) or not (1 <= slot <= 30):
                cmd.is_valid = False
                cmd.error_code = "INVALID_SLOT"
                cmd.error_message = "Укажите номер заказа от 1 до 30"
            elif not isinstance(bid, (int, float)) or not (rules.min_bid_rub <= bid <= rules.max_bid_rub):
                cmd.is_valid = False
                cmd.error_code = "BID_OUT_OF_RANGE"
                cmd.error_message = f"Ставка от {rules.min_bid_rub} до {rules.max_bid_rub} рублей"

        elif cmd.intent == "COMPARE_SLOTS" and isinstance(val, tuple):
            a, b = val
            if not (1 <= a <= 30 and 1 <= b <= 30 and a != b):
                cmd.is_valid = False
                cmd.error_code = "INVALID_SLOT"
                cmd.error_message = "Укажите два разных номера заказа"

        elif cmd.intent in ("BID_DELTA", "BID_DECREASE"):
            if not isinstance(val, (int, float)) or not (10 <= val <= 5_000):
                cmd.is_valid = False
                cmd.error_code = "BID_DELTA_OUT_OF_RANGE"
                cmd.error_message = "Шаг ставки от 10 до 5000 рублей"

        elif cmd.intent in ("SELECT_ORDER", "ACCEPT_SLOT", "SKIP_SLOT", "COMPLETE_ORDER_SLOT", "CANCEL_ORDER_SLOT", "SWITCH_MY_ORDER"):
            if not isinstance(val, int) or not (1 <= val <= 30):
                cmd.is_valid = False
                cmd.error_code = "INVALID_SLOT"
                cmd.error_message = "Укажите номер заказа от 1 до 30"

        elif cmd.intent == "SET_MIN_PRICE":
            if not isinstance(val, (int, float)) or not (rules.min_filter_price_rub <= val <= rules.max_filter_price_rub):
                cmd.is_valid = False
                cmd.error_code = "PRICE_OUT_OF_RANGE"
                cmd.error_message = f"Минимальная цена от {rules.min_filter_price_rub} до {rules.max_filter_price_rub} рублей"

        elif cmd.intent == "SET_MIN_HOURLY":
            if not isinstance(val, (int, float)) or not (rules.min_hourly_rub <= val <= rules.max_hourly_rub):
                cmd.is_valid = False
                cmd.error_code = "HOURLY_OUT_OF_RANGE"
                cmd.error_message = f"Доходность от {rules.min_hourly_rub} до {rules.max_hourly_rub} в час"

        elif cmd.intent == "SET_MAX_DIST":
            if not isinstance(val, (int, float)) or not (rules.min_pickup_km <= val <= rules.max_pickup_km):
                cmd.is_valid = False
                cmd.error_code = "DIST_OUT_OF_RANGE"
                min_m = int(rules.min_pickup_km * 1000)
                max_km = int(rules.max_pickup_km)
                cmd.error_message = f"Подача от {min_m} метров до {max_km} километров"

        elif cmd.intent in ("SET_MIN_TRIP_KM", "SET_MAX_TRIP_KM"):
            if not isinstance(val, (int, float)) or not (rules.min_trip_km_bound <= val <= rules.max_trip_km_bound):
                cmd.is_valid = False
                cmd.error_code = "TRIP_DIST_OUT_OF_RANGE"
                cmd.error_message = "Длина поездки от 500 метров до 100 километров"

        elif cmd.intent in ("SET_MIN_TRIP_MIN", "SET_MAX_TRIP_MIN"):
            if not isinstance(val, (int, float)) or not (rules.min_trip_min_bound <= val <= rules.max_trip_min_bound):
                cmd.is_valid = False
                cmd.error_code = "TRIP_TIME_OUT_OF_RANGE"
                cmd.error_message = f"Время поездки от {rules.min_trip_min_bound} до {rules.max_trip_min_bound} минут"

        elif cmd.intent == "SET_GOAL":
            if not isinstance(val, (int, float)) or not (rules.min_goal_rub <= val <= rules.max_goal_rub):
                cmd.is_valid = False
                cmd.error_code = "GOAL_OUT_OF_RANGE"
                cmd.error_message = f"Цель от {rules.min_goal_rub} до {rules.max_goal_rub} рублей"

        elif cmd.intent == "MSG_PASSENGER_ETA":
            if not isinstance(val, (int, float)) or not (1 <= val <= 60):
                cmd.is_valid = False
                cmd.error_code = "ETA_OUT_OF_RANGE"
                cmd.error_message = "Время прибытия от 1 до 60 минут"

        elif cmd.intent == "MSG_PASSENGER_TEXT":
            if not isinstance(val, str) or not val.strip():
                cmd.is_valid = False
                cmd.error_code = "EMPTY_MESSAGE"
                cmd.error_message = "Назовите текст сообщения пассажиру"

        elif cmd.intent == "ADD_EXPENSE":
            if not isinstance(val, (int, float)) or not (rules.min_expense_rub <= val <= rules.max_expense_rub):
                cmd.is_valid = False
                cmd.error_code = "EXPENSE_OUT_OF_RANGE"
                cmd.error_message = f"Расход от {rules.min_expense_rub} до {rules.max_expense_rub} рублей"

        elif cmd.intent in ("EXCLUDE_ZONE", "UNEXCLUDE_ZONE", "SELECT_ORDER_ZONE", "SET_TARGET_ZONE", "QUERY_ZONE_INFO"):
            if not isinstance(val, int):
                cmd.is_valid = False
                cmd.error_code = "INVALID_ZONE"
                cmd.error_message = "Укажите номер зоны"
            else:
                in_range = rules.min_zone_id <= val <= rules.max_zone_id
                in_known = (rules.valid_zones is None) or (val in rules.valid_zones)
                if not (in_range and in_known):
                    cmd.is_valid = False
                    cmd.error_code = "INVALID_ZONE"
                    cmd.error_message = "Такой зоны нет в городе"

        elif cmd.intent == "SET_FILTERS" and isinstance(val, dict):
            if "min_price" in val:
                mp = val["min_price"]
                if not (rules.min_filter_price_rub <= mp <= rules.max_filter_price_rub):
                    cmd.is_valid = False
                    cmd.error_code = "PRICE_OUT_OF_RANGE"
                    cmd.error_message = f"Минимальная цена от {rules.min_filter_price_rub} до {rules.max_filter_price_rub} рублей"
                    return cmd
            if "min_hourly" in val:
                mh = val["min_hourly"]
                if not (rules.min_hourly_rub <= mh <= rules.max_hourly_rub):
                    cmd.is_valid = False
                    cmd.error_code = "HOURLY_OUT_OF_RANGE"
                    cmd.error_message = f"Доходность от {rules.min_hourly_rub} до {rules.max_hourly_rub} в час"
                    return cmd
            if "max_pickup_km" in val:
                md = val["max_pickup_km"]
                if not (rules.min_pickup_km <= md <= rules.max_pickup_km):
                    cmd.is_valid = False
                    cmd.error_code = "DIST_OUT_OF_RANGE"
                    min_m = int(rules.min_pickup_km * 1000)
                    max_km = int(rules.max_pickup_km)
                    cmd.error_message = f"Подача от {min_m} метров до {max_km} километров"
                    return cmd
            for tk in ("min_trip_km", "max_trip_km"):
                if tk in val and not (rules.min_trip_km_bound <= val[tk] <= rules.max_trip_km_bound):
                    cmd.is_valid = False
                    cmd.error_code = "TRIP_DIST_OUT_OF_RANGE"
                    cmd.error_message = "Длина поездки от 500 метров до 100 километров"
                    return cmd
            for tm in ("min_trip_min", "max_trip_min"):
                if tm in val and not (rules.min_trip_min_bound <= val[tm] <= rules.max_trip_min_bound):
                    cmd.is_valid = False
                    cmd.error_code = "TRIP_TIME_OUT_OF_RANGE"
                    cmd.error_message = f"Время поездки от {rules.min_trip_min_bound} до {rules.max_trip_min_bound} минут"
                    return cmd
            if "target_zone" in val:
                tz = val["target_zone"]
                if not (isinstance(tz, int) and rules.min_zone_id <= tz <= rules.max_zone_id and (rules.valid_zones is None or tz in rules.valid_zones)):
                    cmd.is_valid = False
                    cmd.error_code = "INVALID_ZONE"
                    cmd.error_message = "Такой зоны нет в городе"
                    return cmd
            for z in val.get("excluded_zones", []) + val.get("unexclude_zones", []):
                if isinstance(z, int):
                    in_range = rules.min_zone_id <= z <= rules.max_zone_id
                    in_known = (rules.valid_zones is None) or (z in rules.valid_zones)
                    if not (in_range and in_known):
                        cmd.is_valid = False
                        cmd.error_code = "INVALID_ZONE"
                        cmd.error_message = "Такой зоны нет в городе"
                        return cmd

        elif cmd.intent == "COMMAND_CHAIN" and isinstance(val, list):
            for sub in val:
                if not sub.is_valid:
                    cmd.is_valid = False
                    cmd.error_code = sub.error_code
                    cmd.error_message = sub.error_message
                    break

        return cmd


class FuzzyCommandParser:
    """Парсер команд на основе процента схожести (0-100%) с поддержкой фильтров и связок команд."""

    UNIT_PATTERN = r"(?:километр\w*|км\b|метр\w*|м\b|рубл\w*|руб\b|р\b|минут\w*|мин\b)"
    DIST_UNITS = ("км", "километр", "м", "метр")
    RUB_UNITS = ("руб", "р")
    TIME_UNITS = ("мин", "минут")
    DIST_INTENTS = {"SET_MAX_DIST", "SET_MIN_TRIP_KM", "SET_MAX_TRIP_KM"}
    TIME_INTENTS = {"SET_MAX_TRIP_MIN", "SET_MIN_TRIP_MIN", "MSG_PASSENGER_ETA"}
    SIM_INTENTS = {"SIM_PAUSE", "SIM_RESUME", "SIM_SPEED_UP", "SIM_SPEED_DOWN", "SIM_RESTART"}
    SLOT_INTENTS = {
        "SELECT_ORDER", "ACCEPT_SLOT", "SKIP_SLOT",
        "COMPLETE_ORDER_SLOT", "CANCEL_ORDER_SLOT", "SWITCH_MY_ORDER",
    }
    ZONE_INTENTS = {"EXCLUDE_ZONE", "UNEXCLUDE_ZONE", "SELECT_ORDER_ZONE", "SET_TARGET_ZONE", "QUERY_ZONE_INFO"}
    FILTER_INTENTS = {
        "SET_MIN_PRICE", "SET_MAX_DIST", "SET_MIN_HOURLY",
        "SET_MIN_TRIP_KM", "SET_MAX_TRIP_KM",
        "SET_MIN_TRIP_MIN", "SET_MAX_TRIP_MIN",
        "SET_TARGET_ZONE", "EXCLUDE_ZONE", "UNEXCLUDE_ZONE",
        "EXCLUDE_OUTSIDE_CITY", "ALLOW_OUTSIDE_CITY",
        "SHORT_TRIPS_ONLY", "NO_SHORT_TRIPS", "NO_LONG_TRIPS", "LONG_TRIPS_ONLY",
    }

    CONNECTOR_SPLIT_RE = re.compile(
        r"\s+(?:а\s+потом|а\s+затем|а\s+также|и\s+потом|и\s+затем|потом|затем|и|а)\s+|\s*,\s*"
    )
    CLAUSE_BOUNDARY_RE = re.compile(
        r"(?<!подача)(?<!поездка)(?<!поездки)(?<!маршрут)(?<!короткие)(?<!длинные)(?<!дорога)(?<!длина)(?<!повысь)(?<!подними)(?<!заказы)(?<!предлагай)(?<!озвучивай)"
        r"\s+(?=(?:не\s+дальше|не\s+далее|подача\b|радиус\b|ближе\b|в\s+пределах|до\s+\d|"
        r"только\s+от|минимум\b|минималка\b|не\s+дешевле|не\s+меньше|цена\s+от|доходность\b|"
        r"поездка\b|поездки\b|маршрут\b|не\s+длиннее|не\s+короче|не\s+дольше|"
        r"домой\s+в|только\s+в\s+зону|целевая\s+зона|"
        r"в\s+область|без\s+области|без\s+пригорода|только\s+по\s+городу|верни\s+область|"
        r"исключи\b|убери\s+зону|кроме\s+зоны|без\s+зоны|без\s+\d+\s+зоны|верни\s+зону|"
        r"цель\s+\d|план\s+\d))"
    )

    BID_SLOT_PATTERNS = [
        (
            re.compile(
                r"^(?:на|в|по|за)\s+(?:заказ\s+|номер\s+)?(\d{1,2})(?:\s+заказ\w*)?\s+"
                r"(?:поставь|ставь|поставить|предложи|ставка|кинь|заряди|давай\s+за|за|цена)?\s*(\d{2,5})\s*(?:рубл\w*|руб\b|р\b)?$"
            ),
            "slot_first",
        ),
        (
            re.compile(
                r"^(?:поставь|ставь|поставить|предложи|ставка|кинь|заряди)\s+(\d{2,5})\s*(?:рубл\w*|руб\b|р\b)?\s+"
                r"(?:на|в|по|за)\s+(?:заказ\s+|номер\s+)?(\d{1,2})(?:\s+заказ\w*)?$"
            ),
            "bid_first",
        ),
        (
            re.compile(
                r"^(?:заказ\s+|номер\s+)?(\d{1,2})\s+заказ\w*\s+"
                r"(?:поставь|ставь|предложи|за|цена)?\s*(\d{2,5})\s*(?:рубл\w*|руб\b|р\b)?$"
            ),
            "slot_first",
        ),
        (
            re.compile(
                r"^(?:поставь|ставь|поставить|предложи|ставка|кинь|заряди)\s+"
                r"(?:на|в|по|за)\s+(?:заказ\s+|номер\s+)?(\d{1,2})(?:\s+заказ\w*)?\s+"
                r"(?:цену\s+|ставку\s+)?(\d{2,5})\s*(?:рубл\w*|руб\b|р\b)?$"
            ),
            "slot_first",
        ),
    ]

    COMPARE_SLOTS_RE = re.compile(
        r"^(?:сравни|что\s+лучше|какой\s+лучше)\s+(?:заказ\s+)?(\d{1,2})(?:\s+заказ\w*)?\s+(?:и|или|с)\s+(?:заказ\s+)?(\d{1,2})(?:\s+заказ\w*)?$"
    )

    FREE_MESSAGE_RE = re.compile(
        r"^(?:напиши|написать|отправь|отправить|передай|передать|скажи|сообщи|сообщение)\s+"
        r"(?:сообщение\s+)?(?:пассажиру|клиенту)(?:\s+что)?\s+(.+)$",
        re.IGNORECASE,
    )

    @classmethod
    def _is_time_unit(cls, unit: str) -> bool:
        return bool(unit) and unit.startswith("мин")

    @classmethod
    def _is_dist_unit(cls, unit: str) -> bool:
        if not unit or cls._is_time_unit(unit):
            return False
        return unit == "м" or unit.startswith(("км", "километр", "метр"))

    @classmethod
    def _is_rub_unit(cls, unit: str) -> bool:
        return bool(unit) and (unit == "р" or unit.startswith("руб"))

    @classmethod
    def _extract_number_and_template(cls, text: str) -> Tuple[Optional[float], str, str]:
        cleaned = re.sub(r"[^\w\s.]", " ", text.lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        num_match = re.search(rf"\b(\d+(?:\.\d+)?)\s*({cls.UNIT_PATTERN})?", cleaned)
        if not num_match:
            return None, "", cleaned

        raw_val = float(num_match.group(1))
        unit = num_match.group(2) or ""

        template_str = (cleaned[:num_match.start()] + " {num} " + cleaned[num_match.end():]).strip()
        template_str = re.sub(r"\s+", " ", template_str)
        return raw_val, unit, template_str

    @classmethod
    def _try_parse_free_message(
        cls,
        clean_text: str,
        raw_text: str,
        driver_end_ts: str,
        stt_latency_ms: float,
        rules: ValidationRules,
    ) -> Optional[DriverCommand]:
        """Извлекает произвольный текст сообщения пассажиру вида 'напиши пассажиру ...'."""
        cleaned = re.sub(r"\s+", " ", clean_text.strip())
        m = cls.FREE_MESSAGE_RE.match(cleaned)
        if not m:
            return None
        body = m.group(1).strip(" ,.;:-")
        if not body:
            return None
        cmd = DriverCommand(
            intent="MSG_PASSENGER_TEXT",
            value=body,
            confidence=96.0,
            matched_template="напиши пассажиру {text}",
            raw_text=raw_text,
            clean_text=clean_text,
            driver_end_ts=driver_end_ts,
            stt_latency_ms=stt_latency_ms,
        )
        return CommandValidator.validate(cmd, rules)

    @classmethod
    def _try_parse_two_number_command(
        cls,
        clean_text: str,
        raw_text: str,
        driver_end_ts: str,
        stt_latency_ms: float,
        rules: ValidationRules,
    ) -> Optional[DriverCommand]:
        """Разбирает специальные команды с двумя числами (ставка на слот, сравнение двух слотов)."""
        cleaned = re.sub(r"[^\w\s.]", " ", clean_text.lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        m_cmp = cls.COMPARE_SLOTS_RE.match(cleaned)
        if m_cmp:
            cmd = DriverCommand(
                intent="COMPARE_SLOTS",
                value=(int(m_cmp.group(1)), int(m_cmp.group(2))),
                confidence=96.0,
                matched_template="сравни {a} и {b}",
                raw_text=raw_text,
                clean_text=clean_text,
                driver_end_ts=driver_end_ts,
                stt_latency_ms=stt_latency_ms,
            )
            return CommandValidator.validate(cmd, rules)

        for rx, order_kind in cls.BID_SLOT_PATTERNS:
            m = rx.match(cleaned)
            if not m:
                continue
            if order_kind == "slot_first":
                slot, bid = int(m.group(1)), int(m.group(2))
            else:
                bid, slot = int(m.group(1)), int(m.group(2))
            cmd = DriverCommand(
                intent="BID_SLOT",
                value={"slot": slot, "bid": bid},
                confidence=96.0,
                matched_template="на {slot} ставь {bid}",
                raw_text=raw_text,
                clean_text=clean_text,
                driver_end_ts=driver_end_ts,
                stt_latency_ms=stt_latency_ms,
            )
            return CommandValidator.validate(cmd, rules)

        return None

    @classmethod
    def _parse_single(
        cls,
        clean_text: str,
        raw_text: str,
        driver_end_ts: str,
        stt_latency_ms: float,
        min_similarity: float,
        rules: ValidationRules,
        allow_sim_controls: bool = False,
    ) -> DriverCommand:
        free_msg = cls._try_parse_free_message(clean_text, raw_text, driver_end_ts, stt_latency_ms, rules)
        if free_msg is not None:
            return free_msg

        two_num = cls._try_parse_two_number_command(clean_text, raw_text, driver_end_ts, stt_latency_ms, rules)
        if two_num is not None:
            return two_num

        num_val, unit, phrase_template = cls._extract_number_and_template(clean_text)

        if num_val is not None and cls._is_dist_unit(unit) and phrase_template == "{num}":
            km_val = round(num_val / 1000.0, 3) if unit.startswith("м") else num_val
            cmd = DriverCommand(
                intent="SET_MAX_DIST",
                value=km_val,
                confidence=95.0,
                matched_template="{num} " + unit,
                raw_text=raw_text,
                clean_text=clean_text,
                driver_end_ts=driver_end_ts,
                stt_latency_ms=stt_latency_ms,
            )
            return CommandValidator.validate(cmd, rules)

        if num_val is not None and cls._is_rub_unit(unit) and phrase_template == "{num}":
            cmd = DriverCommand(
                intent="BID",
                value=int(round(num_val)),
                confidence=92.0,
                matched_template="{num} " + unit,
                raw_text=raw_text,
                clean_text=clean_text,
                driver_end_ts=driver_end_ts,
                stt_latency_ms=stt_latency_ms,
            )
            return CommandValidator.validate(cmd, rules)

        if num_val is not None and not unit and (
            phrase_template == "{num}"
            or (phrase_template == "до {num}" and num_val > rules.max_pickup_km)
        ):
            return DriverCommand(
                intent="UNKNOWN",
                value=None,
                confidence=0.0,
                matched_template="",
                raw_text=raw_text,
                clean_text=clean_text,
                driver_end_ts=driver_end_ts,
                stt_latency_ms=stt_latency_ms,
                is_valid=True,
            )

        best_intent = "UNKNOWN"
        best_score = 0.0
        best_template = ""

        templates_pool = NUMERIC_TEMPLATES if num_val is not None else TEXT_TEMPLATES
        has_hourly_hint = "в час" in phrase_template or "доходност" in phrase_template
        has_zone_word = bool(re.search(r"\b(?:зон\w*|район\w*)\b", phrase_template))
        has_price_word = bool(
            re.search(r"\b(?:дешевл\w*|дорож\w*|цен\w*|порог\w*|минимал\w*|став\w*|торг\w*|попрос\w*)\b", phrase_template)
        ) or cls._is_rub_unit(unit)
        has_trip_word = bool(re.search(r"\b(?:поездк\w*|маршрут\w*|дорог\w*|длин\w*|коротк\w*)\b", phrase_template))
        has_pickup_word = bool(re.search(r"\b(?:подач\w*|радиус\w*)\b", phrase_template))

        for intent, candidates in templates_pool.items():
            if not allow_sim_controls and intent in cls.SIM_INTENTS:
                continue

            if num_val is not None:
                if cls._is_time_unit(unit):
                    if intent not in cls.TIME_INTENTS:
                        continue
                else:
                    if intent in ("SET_MAX_TRIP_MIN", "SET_MIN_TRIP_MIN"):
                        continue

                if cls._is_dist_unit(unit) and intent not in cls.DIST_INTENTS:
                    continue
                if cls._is_rub_unit(unit) and (
                    intent in cls.DIST_INTENTS or intent in cls.TIME_INTENTS or intent in cls.ZONE_INTENTS or intent in cls.SLOT_INTENTS
                ):
                    continue
                if has_hourly_hint and intent == "SET_MIN_PRICE":
                    continue
                if has_zone_word and (intent in ("SET_MIN_PRICE", "SET_MIN_HOURLY", "BID", "BID_DELTA", "BID_DECREASE") or intent in cls.DIST_INTENTS):
                    continue
                if phrase_template == "{num}" and not cls._is_rub_unit(unit) and intent == "BID":
                    continue
                if intent == "SET_MAX_DIST" and not cls._is_dist_unit(unit) and num_val > rules.max_pickup_km:
                    continue
                if phrase_template.startswith("до ") and intent in ("BID", "SET_MIN_PRICE", "SET_MIN_HOURLY", "SET_MIN_TRIP_KM", "SET_MIN_TRIP_MIN"):
                    continue
                if has_price_word and (intent in cls.ZONE_INTENTS or intent in cls.SLOT_INTENTS or intent in cls.DIST_INTENTS):
                    continue
                if has_pickup_word and intent in ("SET_MAX_TRIP_KM", "SET_MIN_TRIP_KM"):
                    continue
                if has_trip_word and not has_pickup_word and intent == "SET_MAX_DIST":
                    continue
                if intent in cls.SLOT_INTENTS and (num_val > 30 or not float(num_val).is_integer()):
                    continue

            for cand in candidates:
                score = FuzzyMatcher.similarity_percent(phrase_template, cand)
                if score > best_score:
                    best_score = score
                    best_intent = intent
                    best_template = cand

        if best_score < min_similarity:
            return DriverCommand(
                intent="UNKNOWN",
                value=None,
                confidence=best_score,
                matched_template=best_template,
                raw_text=raw_text,
                clean_text=clean_text,
                driver_end_ts=driver_end_ts,
                stt_latency_ms=stt_latency_ms,
                is_valid=True,
            )

        final_value: Any = None
        if num_val is not None:
            if best_intent in cls.DIST_INTENTS:
                final_value = round(num_val / 1000.0, 3) if unit.startswith("м") else num_val
            else:
                final_value = int(round(num_val))

        cmd = DriverCommand(
            intent=best_intent,
            value=final_value,
            confidence=best_score,
            matched_template=best_template,
            raw_text=raw_text,
            clean_text=clean_text,
            driver_end_ts=driver_end_ts,
            stt_latency_ms=stt_latency_ms,
        )
        return CommandValidator.validate(cmd, rules)

    @classmethod
    def _split_clauses(cls, clean_text: str) -> List[str]:
        """Разбивает составную фразу по союзам, запятым или границам условий."""
        primary = [p.strip() for p in cls.CONNECTOR_SPLIT_RE.split(clean_text) if p.strip()]
        clauses: List[str] = []
        for chunk in primary:
            sub_parts = [s.strip() for s in cls.CLAUSE_BOUNDARY_RE.split(chunk) if s.strip()]
            clauses.extend(sub_parts)
        return clauses

    @classmethod
    def _merge_filter_subcommands(
        cls,
        sub_cmds: List[DriverCommand],
        raw_text: str,
        clean_text: str,
        driver_end_ts: str,
        stt_latency_ms: float,
        rules: ValidationRules,
    ) -> Optional[DriverCommand]:
        """Объединяет список фильтр-команд в единый пакетный интент SET_FILTERS."""
        filters: Dict[str, Any] = {}
        for sub in sub_cmds:
            if sub.intent == "SET_MIN_PRICE":
                filters["min_price"] = sub.value
            elif sub.intent == "SET_MAX_DIST":
                filters["max_pickup_km"] = sub.value
            elif sub.intent == "SET_MIN_HOURLY":
                filters["min_hourly"] = sub.value
            elif sub.intent == "SET_MIN_TRIP_KM":
                filters["min_trip_km"] = sub.value
            elif sub.intent == "SET_MAX_TRIP_KM":
                filters["max_trip_km"] = sub.value
            elif sub.intent == "SET_MIN_TRIP_MIN":
                filters["min_trip_min"] = sub.value
            elif sub.intent == "SET_MAX_TRIP_MIN":
                filters["max_trip_min"] = sub.value
            elif sub.intent == "SHORT_TRIPS_ONLY":
                filters["max_trip_km"] = 5.0
            elif sub.intent == "NO_SHORT_TRIPS":
                filters["min_trip_km"] = 3.0
            elif sub.intent == "NO_LONG_TRIPS":
                filters["max_trip_km"] = 10.0
            elif sub.intent == "LONG_TRIPS_ONLY":
                filters["min_trip_km"] = 8.0
            elif sub.intent == "SET_TARGET_ZONE" and isinstance(sub.value, int):
                filters["target_zone"] = sub.value
            elif sub.intent == "EXCLUDE_ZONE" and isinstance(sub.value, int):
                filters.setdefault("excluded_zones", []).append(sub.value)
            elif sub.intent == "UNEXCLUDE_ZONE" and isinstance(sub.value, int):
                filters.setdefault("unexclude_zones", []).append(sub.value)
            elif sub.intent == "EXCLUDE_OUTSIDE_CITY":
                filters["exclude_outside_city"] = True
            elif sub.intent == "ALLOW_OUTSIDE_CITY":
                filters["exclude_outside_city"] = False
            else:
                return None

        if not filters:
            return None

        avg_conf = round(sum(s.confidence for s in sub_cmds) / len(sub_cmds), 1)
        cmd = DriverCommand(
            intent="SET_FILTERS",
            value=filters,
            confidence=avg_conf,
            matched_template=" + ".join(s.matched_template for s in sub_cmds),
            raw_text=raw_text,
            clean_text=clean_text,
            driver_end_ts=driver_end_ts,
            stt_latency_ms=stt_latency_ms,
        )
        return CommandValidator.validate(cmd, rules)

    @classmethod
    def _try_parse_compound(
        cls,
        clean_text: str,
        raw_text: str,
        driver_end_ts: str,
        stt_latency_ms: float,
        min_similarity: float,
        rules: ValidationRules,
        allow_sim_controls: bool = False,
    ) -> Optional[DriverCommand]:
        """Разбирает составные фильтры и произвольные связки команд (COMMAND_CHAIN)."""
        parts = cls._split_clauses(clean_text)
        if not (2 <= len(parts) <= 5):
            return None

        sub_cmds: List[DriverCommand] = []
        for part in parts:
            sub = cls._parse_single(
                part,
                part,
                driver_end_ts,
                stt_latency_ms,
                min_similarity,
                rules,
                allow_sim_controls=allow_sim_controls,
            )
            if sub.intent == "UNKNOWN":
                return None
            sub_cmds.append(sub)

        if all(s.intent in cls.FILTER_INTENTS for s in sub_cmds):
            merged = cls._merge_filter_subcommands(
                sub_cmds, raw_text, clean_text, driver_end_ts, stt_latency_ms, rules
            )
            if merged is not None:
                return merged

        avg_conf = round(sum(s.confidence for s in sub_cmds) / len(sub_cmds), 1)
        cmd = DriverCommand(
            intent="COMMAND_CHAIN",
            value=sub_cmds,
            confidence=avg_conf,
            matched_template=" + ".join(s.matched_template for s in sub_cmds),
            raw_text=raw_text,
            clean_text=clean_text,
            driver_end_ts=driver_end_ts,
            stt_latency_ms=stt_latency_ms,
        )
        return CommandValidator.validate(cmd, rules)

    @classmethod
    def parse(
        cls,
        clean_text: str,
        raw_text: str,
        driver_end_ts: str,
        stt_latency_ms: float,
        min_similarity: float = 75.0,
        rules: Optional[ValidationRules] = None,
        allow_sim_controls: bool = False,
    ) -> DriverCommand:
        if rules is None:
            rules = ValidationRules()

        if not re.search(r"\s+(?:и|потом|затем)\s+(?:позвони|набери|сбрось|положи|заверши|отмени)\b", clean_text, re.IGNORECASE):
            free_msg = cls._try_parse_free_message(clean_text, raw_text, driver_end_ts, stt_latency_ms, rules)
            if free_msg is not None:
                return free_msg

        two_num = cls._try_parse_two_number_command(clean_text, raw_text, driver_end_ts, stt_latency_ms, rules)
        if two_num is not None:
            return two_num

        # Сначала пробуем разобрать цельную фразу; если точное совпадение (от 90%) — не дробим по союзам
        single_direct = cls._parse_single(
            clean_text,
            raw_text,
            driver_end_ts,
            stt_latency_ms,
            min_similarity,
            rules,
            allow_sim_controls=allow_sim_controls,
        )
        if single_direct.intent != "UNKNOWN" and single_direct.confidence >= 90.0:
            return single_direct

        compound = cls._try_parse_compound(
            clean_text,
            raw_text,
            driver_end_ts,
            stt_latency_ms,
            min_similarity,
            rules,
            allow_sim_controls=allow_sim_controls,
        )
        if compound is not None:
            return compound

        return single_direct
