import re
from typing import Any, Dict, List, Optional, Tuple

from models import DriverCommand, ValidationRules
from stt.matcher import FuzzyMatcher
from stt.templates import NUMERIC_TEMPLATES, TEXT_TEMPLATES


class CommandValidator:
    """Проверяет значения команды и формирует короткие ошибки (< 12 слов)."""

    @staticmethod
    def validate(cmd: DriverCommand, rules: ValidationRules) -> DriverCommand:
        val = cmd.value

        if cmd.intent == "BID":
            if not isinstance(val, (int, float)) or not (rules.min_bid_rub <= val <= rules.max_bid_rub):
                cmd.is_valid = False
                cmd.error_code = "BID_OUT_OF_RANGE"
                cmd.error_message = f"Ставка от {rules.min_bid_rub} до {rules.max_bid_rub} рублей"

        elif cmd.intent == "BID_DELTA":
            if not isinstance(val, (int, float)) or not (10 <= val <= 5_000):
                cmd.is_valid = False
                cmd.error_code = "BID_DELTA_OUT_OF_RANGE"
                cmd.error_message = "Надбавка от 10 до 5000 рублей"

        elif cmd.intent == "SET_MIN_PRICE":
            if not isinstance(val, (int, float)) or not (rules.min_filter_price_rub <= val <= rules.max_filter_price_rub):
                cmd.is_valid = False
                cmd.error_code = "PRICE_OUT_OF_RANGE"
                cmd.error_message = f"Минимальная цена от {rules.min_filter_price_rub} до {rules.max_filter_price_rub} рублей"

        elif cmd.intent == "SET_MAX_DIST":
            if not isinstance(val, (int, float)) or not (rules.min_pickup_km <= val <= rules.max_pickup_km):
                cmd.is_valid = False
                cmd.error_code = "DIST_OUT_OF_RANGE"
                min_m = int(rules.min_pickup_km * 1000)
                max_km = int(rules.max_pickup_km)
                cmd.error_message = f"Подача от {min_m} метров до {max_km} километров"

        elif cmd.intent == "EXCLUDE_ZONE":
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
            if "max_pickup_km" in val:
                md = val["max_pickup_km"]
                if not (rules.min_pickup_km <= md <= rules.max_pickup_km):
                    cmd.is_valid = False
                    cmd.error_code = "DIST_OUT_OF_RANGE"
                    min_m = int(rules.min_pickup_km * 1000)
                    max_km = int(rules.max_pickup_km)
                    cmd.error_message = f"Подача от {min_m} метров до {max_km} километров"
                    return cmd
            for z in val.get("excluded_zones", []):
                if isinstance(z, int):
                    in_range = rules.min_zone_id <= z <= rules.max_zone_id
                    in_known = (rules.valid_zones is None) or (z in rules.valid_zones)
                    if not (in_range and in_known):
                        cmd.is_valid = False
                        cmd.error_code = "INVALID_ZONE"
                        cmd.error_message = "Такой зоны нет в городе"
                        return cmd

        return cmd


class FuzzyCommandParser:
    """Парсер команд на основе процента схожести (0-100%) с поддержкой составных фильтров."""

    UNIT_PATTERN = r"(?:километр\w*|км\b|метр\w*|м\b|рубл\w*|руб\b|р\b)"
    DIST_UNITS = ("км", "километр", "м", "метр")
    RUB_UNITS = ("руб", "р")

    @classmethod
    def _is_dist_unit(cls, unit: str) -> bool:
        return bool(unit) and any(unit.startswith(p) for p in cls.DIST_UNITS)

    @classmethod
    def _is_rub_unit(cls, unit: str) -> bool:
        return bool(unit) and any(unit.startswith(p) for p in cls.RUB_UNITS)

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
    def _parse_single(
        cls,
        clean_text: str,
        raw_text: str,
        driver_end_ts: str,
        stt_latency_ms: float,
        min_similarity: float,
        rules: ValidationRules,
    ) -> DriverCommand:
        num_val, unit, phrase_template = cls._extract_number_and_template(clean_text)

        # Явное число с единицей расстояния ("2 километра", "500 метров")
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

        # Явное число с валютой ("400 рублей") -> ставка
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

        best_intent = "UNKNOWN"
        best_score = 0.0
        best_template = ""

        templates_pool = NUMERIC_TEMPLATES if num_val is not None else TEXT_TEMPLATES

        for intent, candidates in templates_pool.items():
            if num_val is not None:
                if cls._is_dist_unit(unit) and intent != "SET_MAX_DIST":
                    continue
                if cls._is_rub_unit(unit) and intent in ("SET_MAX_DIST", "EXCLUDE_ZONE"):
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
            if best_intent == "SET_MAX_DIST":
                final_value = round(num_val / 1000.0, 3) if unit.startswith("м") else num_val
            elif best_intent in ("BID", "BID_DELTA", "SET_MIN_PRICE", "EXCLUDE_ZONE"):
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
    def _try_parse_compound_filters(
        cls,
        clean_text: str,
        raw_text: str,
        driver_end_ts: str,
        stt_latency_ms: float,
        min_similarity: float,
        rules: ValidationRules,
    ) -> Optional[DriverCommand]:
        """Разбирает составные фильтры вида 'только от 300 рублей и не дальше 3 км до подачи'."""
        parts = [p.strip() for p in re.split(r"\s+(?:и|а)\s+|,", clean_text) if p.strip()]
        if len(parts) < 2:
            return None

        filters: Dict[str, Any] = {}
        scores: List[float] = []
        matched: List[str] = []

        for part in parts:
            sub = cls._parse_single(part, part, driver_end_ts, stt_latency_ms, min_similarity, rules)
            if sub.intent == "SET_MIN_PRICE":
                filters["min_price"] = sub.value
            elif sub.intent == "SET_MAX_DIST":
                filters["max_pickup_km"] = sub.value
            elif sub.intent == "EXCLUDE_ZONE" and isinstance(sub.value, int):
                filters.setdefault("excluded_zones", []).append(sub.value)
            else:
                return None

            scores.append(sub.confidence)
            matched.append(sub.matched_template)

        if len(filters) < 2:
            return None

        cmd = DriverCommand(
            intent="SET_FILTERS",
            value=filters,
            confidence=round(sum(scores) / len(scores), 1),
            matched_template=" + ".join(matched),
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
    ) -> DriverCommand:
        if rules is None:
            rules = ValidationRules()

        compound = cls._try_parse_compound_filters(
            clean_text, raw_text, driver_end_ts, stt_latency_ms, min_similarity, rules
        )
        if compound is not None:
            return compound

        return cls._parse_single(
            clean_text, raw_text, driver_end_ts, stt_latency_ms, min_similarity, rules
        )
