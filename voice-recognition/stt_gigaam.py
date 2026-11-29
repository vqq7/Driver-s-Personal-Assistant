import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import gigaam
import gigaam.model
import gigaam.preprocess
import numpy as np
import sounddevice as sd
import torch


# --- Патч для GigaAM: передаем аудио из RAM напрямую, без ffmpeg и временных файлов ---
_orig_load_audio = gigaam.preprocess.load_audio

def _fast_load_audio(audio_input, sr: int = 16000):
    if isinstance(audio_input, np.ndarray):
        return torch.from_numpy(audio_input).float()
    if isinstance(audio_input, torch.Tensor):
        return audio_input.float()
    return _orig_load_audio(audio_input, sr=sr)

gigaam.preprocess.load_audio = _fast_load_audio
gigaam.model.load_audio = _fast_load_audio
# --------------------------------------------------------------------------------------


@dataclass
class ValidationRules:
    """Жесткие ограничения на числовые значения команд водителя."""
    min_bid_rub: int = 50
    max_bid_rub: int = 50_000
    min_filter_price_rub: int = 50
    max_filter_price_rub: int = 30_000
    min_pickup_km: float = 0.2       # 200 метров
    max_pickup_km: float = 30.0      # 30 километров
    min_zone_id: int = 1
    max_zone_id: int = 100
    valid_zones: Optional[Set[int]] = None


@dataclass
class DriverCommand:
    intent: str                           # Код команды: ACCEPT, BID, SKIP и т.д.
    value: Optional[Any]                  # Параметр команды: 200, 3.0, "область" и т.д.
    confidence: float                     # Процент схожести с эталонной командой (0.0 - 100.0)
    matched_template: str                 # С каким эталоном совпала фраза
    raw_text: str                         # Исходный текст от GigaAM
    clean_text: str                       # Текст после нормализации чисел и удаления wake-word
    driver_end_ts: str                    # Точное время окончания речи водителя для log.csv
    stt_latency_ms: float                 # Время работы STT в миллисекундах
    is_valid: bool = True                 # Прошла ли команда проверку границ
    error_code: Optional[str] = None      # Код ошибки (DIST_OUT_OF_RANGE и т.д.)
    error_message: Optional[str] = None   # Короткий ответ для озвучки (< 12 слов)


class FuzzyMatcher:
    """Вычисляет процент схожести (0-100%) с учетом фонетических ошибок STT."""

    PHONETIC_MAP = str.maketrans({
        "о": "а",
        "ё": "и",
        "е": "и",
        "я": "и",
        "э": "и",
        "ю": "у",
        "ы": "и",
        "й": "и",
        "б": "п",
        "в": "ф",
        "г": "к",
        "д": "т",
        "ж": "ш",
        "з": "с",
    })

    @classmethod
    def phonetic_key(cls, text: str) -> str:
        t = text.lower().strip()
        t = re.sub(r"[ьъ]", "", t)
        t = t.translate(cls.PHONETIC_MAP)
        # Схлопываем двойные согласные ("пассажыр" -> "пасажыр")
        t = re.sub(r"(.)\1+", r"\1", t)
        return t

    @classmethod
    def similarity_percent(cls, query: str, candidate: str) -> float:
        q = query.lower().strip()
        c = candidate.lower().strip()
        if not q or not c:
            return 0.0
        if q == c:
            return 100.0

        # 1. Прямая посимвольная схожесть
        direct_ratio = SequenceMatcher(None, q, c).ratio()

        # 2. Фонетическая схожесть (прощает ошибки в безударных гласных и звонких/глухих)
        pq = cls.phonetic_key(q)
        pc = cls.phonetic_key(c)
        phonetic_ratio = SequenceMatcher(None, pq, pc).ratio()

        # Взвешенное среднее: 60% точное написание + 40% звучание
        score = (0.6 * direct_ratio + 0.4 * phonetic_ratio) * 100.0

        # Защита от путаницы противоположных команд ("беру" vs "не беру")
        q_has_neg = bool(re.search(r"\b(?:не|ни|без)\b", q))
        c_has_neg = bool(re.search(r"\b(?:не|ни|без)\b", c))
        if q_has_neg != c_has_neg:
            score *= 0.55

        return round(score, 1)


class RussianNumberNormalizer:
    """Переводит числительные (включая тысячи, миллионы и дробные) в цифры."""

    UNITS = {
        "ноль": 0, "нуль": 0,
        "один": 1, "одна": 1, "одну": 1, "одного": 1,
        "два": 2, "две": 2, "двух": 2,
        "три": 3, "трех": 3, "трёх": 3,
        "четыре": 4, "четырех": 4, "четырёх": 4,
        "пять": 5, "пяти": 5,
        "шесть": 6, "шести": 6,
        "семь": 7, "семи": 7,
        "восемь": 8, "восьми": 8,
        "девять": 9, "девяти": 9,
        "десять": 10, "десяти": 10,
        "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
        "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
        "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    }
    TENS = {
        "двадцать": 20, "двадцати": 20,
        "тридцать": 30, "тридцати": 30,
        "сорок": 40, "сорока": 40,
        "пятьдесят": 50, "пятидесяти": 50,
        "шестьдесят": 60, "шестидесяти": 60,
        "семьдесят": 70, "семидесяти": 70,
        "восемьдесят": 80, "восьмидесяти": 80,
        "девяносто": 90, "девяноста": 90,
    }
    HUNDREDS = {
        "сто": 100, "ста": 100,
        "двести": 200, "двухсот": 200,
        "триста": 300, "трехсот": 300, "трёхсот": 300,
        "четыреста": 400, "четырехсот": 400, "четырёхсот": 400,
        "пятьсот": 500, "пятисот": 500,
        "шестьсот": 600, "шестисот": 600,
        "семьсот": 700, "семисот": 700,
        "восемьсот": 800, "восьмисот": 800,
        "девятьсот": 900, "девятисот": 900,
    }
    MULTIPLIERS = {
        "тысяча": 1_000, "тысячи": 1_000, "тысяч": 1_000, "тыщ": 1_000,
        "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000, "лям": 1_000_000,
    }

    @classmethod
    def normalize(cls, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"\bполкилометр\w*\b", "0.5 км", text)
        text = re.sub(r"\bполтор[аы]\b", "1.5", text)

        tokens = re.findall(r"\d+\.\d+|\w+|[^\w\s]", text, re.UNICODE)
        result = []
        total_val = 0
        current_chunk = 0
        has_number = False

        for token in tokens:
            if token in cls.MULTIPLIERS:
                mult = cls.MULTIPLIERS[token]
                total_val += (current_chunk if current_chunk > 0 else 1) * mult
                current_chunk = 0
                has_number = True
            elif token in cls.HUNDREDS:
                current_chunk += cls.HUNDREDS[token]
                has_number = True
            elif token in cls.TENS:
                current_chunk += cls.TENS[token]
                has_number = True
            elif token in cls.UNITS:
                current_chunk += cls.UNITS[token]
                has_number = True
            else:
                if has_number:
                    result.append(str(total_val + current_chunk))
                    total_val = 0
                    current_chunk = 0
                    has_number = False
                result.append(token)

        if has_number:
            result.append(str(total_val + current_chunk))

        normalized = " ".join(result)
        normalized = re.sub(
            r"\b(\d+)\s+с\s+половиной\b",
            lambda m: f"{int(m.group(1)) + 0.5}",
            normalized,
        )
        return normalized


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
    """
    Парсер команд на основе процента схожести (0-100%).
    Поддерживает как команды с числами ({num}), так и фразовые команды.
    """

    # Эталонные шаблоны команд С ЧИСЛОМ ({num})
    NUMERIC_TEMPLATES: Dict[str, List[str]] = {
        "BID": [
            "поставь {num}",
            "ставь {num}",
            "поставить {num}",
            "предложи {num}",
            "ставка {num}",
            "кинь {num}",
            "заряди {num}",
            "давай за {num}",
            "за {num}",
            "{num} ставь",
            "{num} поставь",
        ],
        "SET_MIN_PRICE": [
            "только от {num}",
            "минимум {num}",
            "минималка {num}",
            "цена от {num}",
            "заказы от {num}",
            "порог {num}",
            "не дешевле {num}",
            "дешевле {num} не предлагай",
            "от {num}",
        ],
        "SET_MAX_DIST": [
            "не дальше {num}",
            "не далее {num}",
            "подача до {num}",
            "до {num}",
            "максимум {num}",
            "радиус {num}",
            "ближе {num}",
            "в пределах {num}",
        ],
        "EXCLUDE_ZONE": [
            "исключи зону {num}",
            "убери зону {num}",
            "не бери зону {num}",
            "кроме зоны {num}",
            "без зоны {num}",
            "исключи район {num}",
            "не бери {num}",
        ],
    }

    # Эталонные шаблоны команд БЕЗ ЧИСЛА
    TEXT_TEMPLATES: Dict[str, List[str]] = {
        "ACCEPT": [
            "прими",
            "принимай",
            "принять",
            "бери",
            "беру",
            "берем",
            "забирай",
            "возьми",
            "взять",
            "согласен",
            "поехали",
            "подходит",
            "устраивает",
            "хватаем",
            "да",
            "окей",
        ],
        "SKIP": [
            "пропусти",
            "пропускай",
            "пропустить",
            "дальше",
            "следующий",
            "отклони",
            "отказ",
            "мимо",
            "скип",
            "не беру",
            "не надо",
            "не подходит",
            "в топку",
            "убирай",
        ],
        "RESET_FILTERS": [
            "сбрось фильтры",
            "убери фильтры",
            "сними ограничения",
            "очисти фильтры",
            "показывай все",
            "без фильтров",
            "верни все заказы",
        ],
        "EXCLUDE_ZONE_AREA": [
            "в область не беру",
            "без области",
            "за город не поеду",
            "не предлагай в область",
            "в аэропорт не беру",
            "без аэропорта",
        ],
        "QUERY_EARNINGS": [
            "сколько я заработал",
            "сколько вышло",
            "мой заработок",
            "какая выручка",
            "сколько денег",
            "касса",
            "баланс",
        ],
        "QUERY_DEMAND": [
            "где больше заказов",
            "где сейчас заказы",
            "куда поехать",
            "куда сместиться",
            "куда встать",
            "где сейчас спрос",
            "где выгоднее",
        ],
        "QUERY_STATS": [
            "сколько поездок",
            "сколько заказов",
            "сколько я на линии",
            "статистика смены",
            "нужен перерыв",
            "я устал",
        ],
        "PASSENGER_IN": [
            "пассажир в салоне",
            "пассажир сел",
            "я с пассажиром",
            "тихий режим",
            "не мешай",
        ],
        "PASSENGER_OUT": [
            "пассажир вышел",
            "я свободен",
            "высадил пассажира",
            "завершил поездку",
            "включи звук",
        ],
        "WAKE_WORD_OFF": [
            "отключи активацию",
            "выключи активацию",
            "отключи драйви",
            "без активации",
        ],
        "WAKE_WORD_ON": [
            "включи активацию",
            "верни активацию",
            "включи драйви",
        ],
    }

    @classmethod
    def _extract_number_and_template(cls, text: str) -> Tuple[Optional[float], str, str]:
        """
        Извлекает первое число, единицу измерения (км/м/руб) и заменяет число на {num}.
        Например: 'паставь 200 рублей' -> (200.0, 'руб', 'паставь {num}')
        """
        # Убираем пунктуацию
        cleaned = re.sub(r"[^\w\s.]", " ", text.lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        num_match = re.search(r"\b(\d+(?:\.\d+)?)\s*(км|километр\w*|м|метр\w*|рубл\w*|р\b)?", cleaned)
        if not num_match:
            return None, "", cleaned

        raw_val = float(num_match.group(1))
        unit = num_match.group(2) or ""

        # Заменяем число и единицу измерения на {num}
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

        # Выбираем словарь шаблонов: с числом или без числа
        templates_pool = cls.NUMERIC_TEMPLATES if num_val is not None else cls.TEXT_TEMPLATES

        for intent, candidates in templates_pool.items():
            for cand in candidates:
                score = FuzzyMatcher.similarity_percent(phrase_template, cand)
                if score > best_score:
                    best_score = score
                    best_intent = intent
                    best_template = cand

        # Если схожесть ниже порога — команду НЕ выполняем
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

        # Формируем итоговое значение параметра для команды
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


class ContinuousVoiceAssistant:
    WAKE_CANDIDATES = ["драйви", "драйвер", "помощник", "напарник", "ассистент", "drivee"]
    FILLER_PREFIXES = {"эй", "слушай", "алло", "окей", "привет"}

    def __init__(
        self,
        model_name: str = "v2_ctc",
        use_wake_word: bool = True,
        wake_window_s: float = 6.0,
        wake_similarity: float = 75.0,
        cmd_similarity: float = 75.0,
        rules: Optional[ValidationRules] = None,
        device: Optional[str] = None,
        sample_rate: int = 16000,
    ):
        self.sample_rate = sample_rate
        self.use_wake_word = use_wake_word
        self.wake_window_s = wake_window_s
        self.wake_similarity = wake_similarity
        self.cmd_similarity = cmd_similarity
        self.rules = rules or ValidationRules()
        self.awake_until = 0.0
        self.is_running = False

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print(f"[STT] Загрузка GigaAM ({model_name}) на {self.device}...")
        self.model = gigaam.load_model(model_name)
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.device)

        dummy = np.zeros(self.sample_rate, dtype=np.float32)
        with torch.inference_mode():
            self.model.transcribe(dummy)
        print(
            f"[STT] Готов. Wake-word 'Драйви': {'ВКЛ' if self.use_wake_word else 'ВЫКЛ'} "
            f"(порог слова: {self.wake_similarity}%, порог команд: {self.cmd_similarity}%)"
        )

    def set_wake_word_mode(self, enabled: bool):
        self.use_wake_word = enabled
        self.awake_until = 0.0
        print(f"[STT] Ожидание слова 'Драйви': {'ВКЛЮЧЕНО' if enabled else 'ОТКЛЮЧЕНО'}")

    def _match_and_strip_wake_word(self, norm_text: str) -> Tuple[bool, float, str]:
        """Проверяет первые слова фразы на схожесть с 'Драйви' в процентах."""
        words = re.findall(r"\d+\.\d+|\w+", norm_text.lower())
        if not words:
            return False, 0.0, norm_text

        idx = 0
        while idx < len(words) and words[idx] in self.FILLER_PREFIXES:
            idx += 1

        if idx >= len(words):
            return False, 0.0, norm_text

        # Проверяем 1-е слово (например "драйвэ") и связку из 2 слов (например "драйв и")
        candidates_to_test = [(words[idx], idx + 1)]
        if idx + 1 < len(words):
            candidates_to_test.append((f"{words[idx]} {words[idx + 1]}", idx + 2))

        best_wake_score = 0.0
        best_cut_idx = idx

        for spoken_chunk, cut_idx in candidates_to_test:
            for wake_ref in self.WAKE_CANDIDATES:
                score = FuzzyMatcher.similarity_percent(spoken_chunk, wake_ref)
                if score > best_wake_score:
                    best_wake_score = score
                    best_cut_idx = cut_idx

        if best_wake_score >= self.wake_similarity:
            remaining = " ".join(words[best_cut_idx:]).strip()
            return True, best_wake_score, remaining

        return False, best_wake_score, " ".join(words)

    def _transcribe(self, audio: np.ndarray) -> Tuple[str, str, float]:
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.transcribe(audio)
            raw_text = (out.text if hasattr(out, "text") else str(out)).strip()
        norm_text = RussianNumberNormalizer.normalize(raw_text)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return raw_text, norm_text, latency_ms

    def _process_utterance(self, audio: np.ndarray, end_ts: datetime) -> Optional[DriverCommand]:
        raw_text, norm_text, latency_ms = self._transcribe(audio)
        if not norm_text:
            return None

        driver_end_ts_str = end_ts.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        clean_text = norm_text

        if self.use_wake_word:
            now = time.time()
            has_wake, wake_score, remaining_text = self._match_and_strip_wake_word(norm_text)

            if has_wake:
                clean_text = remaining_text
                if not clean_text:
                    self.awake_until = now + self.wake_window_s
                    print(
                        f"[WakeWord {wake_score}%] Активирован ('{raw_text}'). "
                        f"Жду команду {self.wake_window_s:.0f} сек..."
                    )
                    return None
                self.awake_until = 0.0
            elif now <= self.awake_until:
                self.awake_until = 0.0
            else:
                print(f"[Игнор: схожесть с 'Драйви' {wake_score}% < {self.wake_similarity}%] '{raw_text}'")
                return None

        cmd = FuzzyCommandParser.parse(
            clean_text=clean_text,
            raw_text=raw_text,
            driver_end_ts=driver_end_ts_str,
            stt_latency_ms=latency_ms,
            min_similarity=self.cmd_similarity,
            rules=self.rules,
        )

        if cmd.intent == "WAKE_WORD_OFF":
            self.set_wake_word_mode(False)
        elif cmd.intent == "WAKE_WORD_ON":
            self.set_wake_word_mode(True)

        return cmd

    def listen_forever(
        self,
        on_command: Callable[[DriverCommand], None],
        silence_threshold: float = 0.015,
        silence_duration_s: float = 0.45,
        max_phrase_s: float = 6.0,
    ):
        chunk_duration = 0.05
        chunk_samples = int(self.sample_rate * chunk_duration)
        silence_chunks_limit = int(silence_duration_s / chunk_duration)
        max_chunks = int(max_phrase_s / chunk_duration)

        pre_roll = deque(maxlen=3)
        frames = []
        speech_started = False
        silent_chunks = 0
        last_speech_ts = datetime.now()

        self.is_running = True
        print("\n[Микрофон активен] Говорите... (Ctrl+C для остановки)\n")

        try:
            with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32") as stream:
                while self.is_running:
                    chunk, _ = stream.read(chunk_samples)
                    chunk_1d = chunk.flatten()
                    rms = float(np.sqrt(np.mean(chunk_1d ** 2)))

                    if rms > silence_threshold:
                        if not speech_started:
                            speech_started = True
                            frames.extend(pre_roll)
                        silent_chunks = 0
                        last_speech_ts = datetime.now()
                        frames.append(chunk_1d)
                    else:
                        if not speech_started:
                            pre_roll.append(chunk_1d)
                        else:
                            frames.append(chunk_1d)
                            silent_chunks += 1

                    if speech_started and (silent_chunks >= silence_chunks_limit or len(frames) >= max_chunks):
                        audio = np.concatenate(frames)
                        frames.clear()
                        speech_started = False
                        silent_chunks = 0

                        cmd = self._process_utterance(audio, last_speech_ts)
                        if cmd is not None:
                            on_command(cmd)

        except KeyboardInterrupt:
            self.is_running = False
            print("\n[STT] Прослушивание остановлено.")


# --- Пример обработки команд с выводом процента схожести ---
def handle_driver_command(cmd: DriverCommand):
    if cmd.intent == "UNKNOWN":
        print(
            f"❓ НЕ РАСПОЗНАНО (макс. схожесть {cmd.confidence}% с '{cmd.matched_template}'): "
            f"'{cmd.raw_text}'"
        )
        return

    if not cmd.is_valid:
        print(
            f"❌ ОШИБКА [{cmd.error_code}] (схожесть {cmd.confidence}%): '{cmd.error_message}' | "
            f"Попытка: {cmd.intent}={cmd.value} ('{cmd.raw_text}')"
        )
        return

    print(
        f"✅ КОМАНДА: {cmd.intent:<15} | "
        f"Параметр: {str(cmd.value):<8} | "
        f"Схожесть: {cmd.confidence:>5}% ('{cmd.matched_template}') | "
        f"Сказано: '{cmd.raw_text}' | "
        f"STT: {cmd.stt_latency_ms} мс"
    )


if __name__ == "__main__":
    rules = ValidationRules(
        min_bid_rub=50,
        max_bid_rub=50_000,
        min_pickup_km=0.2,
        max_pickup_km=30.0,
    )

    assistant = ContinuousVoiceAssistant(
        model_name="v2_ctc",
        use_wake_word=True,
        wake_similarity=75.0,   # Порог схожести для слова "Драйви" (%)
        cmd_similarity=75.0,    # Порог схожести для команд (%)
        rules=rules,
    )

    assistant.listen_forever(
        on_command=handle_driver_command,
        silence_threshold=0.015,
    )