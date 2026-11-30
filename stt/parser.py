import re
from typing import Any, Optional, Tuple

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

        elif cmd.intent == "EXCLUDE_ZONE" and isinstance(val, int):
            in_range = rules.min_zone_id <= val <= rules.max_zone_id
            in_known = (rules.valid_zones is None) or (val in rules.valid_zones)
            if not (in_range and in_known):
                cmd.is_valid = False
                cmd.error_code = "INVALID_ZONE"
                cmd.error_message = "Такой зоны нет в городе"

        return cmd


class FuzzyCommandParser:
    """Парсер команд на основе процента схожести (0-100%)."""

    @classmethod
    def _extract_number_and_template(cls, text: str) -> Tuple[Optional[float], str, str]:
        cleaned = re.sub(r"[^\w\s.]", " ", text.lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        num_match = re.search(r"\b(\d+(?:\.\d+)?)\s*(км|километр\w*|м|метр\w*|рубл\w*|р\b)?", cleaned)
        if not num_match:
            return None, "", cleaned

        raw_val = float(num_match.group(1))
        unit = num_match.group(2) or ""

        template_str = (cleaned[:num_match.start()] + " {num} " + cleaned[num_match.end():]).strip()
        template_str = re.sub(r"\s+", " ", template_str)
        return raw_val, unit, template_str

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

        num_val, unit, phrase_template = cls._extract_number_and_template(clean_text)

        best_intent = "UNKNOWN"
        best_score = 0.0
        best_template = ""

        templates_pool = NUMERIC_TEMPLATES if num_val is not None else TEXT_TEMPLATES

        for intent, candidates in templates_pool.items():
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
            elif best_intent in ("BID", "SET_MIN_PRICE", "EXCLUDE_ZONE"):
                final_value = int(round(num_val))
        elif best_intent == "EXCLUDE_ZONE_AREA":
            best_intent = "EXCLUDE_ZONE"
            final_value = "аэропорт" if "аэропорт" in clean_text else "область"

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
