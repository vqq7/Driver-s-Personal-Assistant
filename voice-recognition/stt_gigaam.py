import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional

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
class DriverCommand:
    intent: str                 # Код команды: ACCEPT, BID, SKIP, SET_MIN_PRICE и т.д.
    value: Optional[Any]        # Параметр команды: ставка (200), дистанция (3.0), зона и т.д.
    raw_text: str               # Исходный текст от GigaAM
    clean_text: str             # Текст после нормализации чисел и удаления wake-word
    driver_end_ts: str          # Точное время окончания речи водителя для log.csv
    stt_latency_ms: float       # Время работы STT в миллисекундах


class RussianNumberNormalizer:
    """Переводит числительные (включая дробные вроде 'полтора' и 'два с половиной') в цифры."""

    UNITS = {
        "ноль": 0, "один": 1, "одна": 1, "одну": 1, "два": 2, "две": 2,
        "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7,
        "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11,
        "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
        "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
        "восемнадцать": 18, "девятнадцать": 19,
    }
    TENS = {
        "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
        "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    }
    HUNDREDS = {
        "сто": 100, "двести": 200, "триста": 300, "четыреста": 400,
        "пятьсот": 500, "шестьсот": 600, "семьсот": 700, "восемьсот": 800,
        "девятьсот": 900,
    }
    THOUSANDS = {"тысяча": 1000, "тысячи": 1000, "тысяч": 1000}

    @classmethod
    def normalize(cls, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"\bполтор[аы]\b", "1.5", text)

        tokens = re.findall(r"\d+\.\d+|\w+|[^\w\s]", text, re.UNICODE)
        result = []
        current_val = 0
        has_number = False

        for token in tokens:
            if token in cls.THOUSANDS:
                current_val = (current_val if current_val > 0 else 1) * 1000
                has_number = True
            elif token in cls.HUNDREDS:
                current_val += cls.HUNDREDS[token]
                has_number = True
            elif token in cls.TENS:
                current_val += cls.TENS[token]
                has_number = True
            elif token in cls.UNITS:
                current_val += cls.UNITS[token]
                has_number = True
            else:
                if has_number:
                    result.append(str(current_val))
                    current_val = 0
                    has_number = False
                result.append(token)

        if has_number:
            result.append(str(current_val))

        normalized = " ".join(result)
        # Превращаем "2 с половиной" -> "2.5"
        normalized = re.sub(
            r"\b(\d+)\s+с\s+половиной\b",
            lambda m: f"{int(m.group(1)) + 0.5}",
            normalized,
        )
        return normalized


class CommandParser:
    """Детерминированный NLU-парсер голосовых команд водителя (< 1 мс)."""

    @staticmethod
    def parse(clean_text: str, raw_text: str, driver_end_ts: str, stt_latency_ms: float) -> DriverCommand:
        t = clean_text.lower().strip()

        def make(intent: str, value: Any = None) -> DriverCommand:
            return DriverCommand(
                intent=intent,
                value=value,
                raw_text=raw_text,
                clean_text=t,
                driver_end_ts=driver_end_ts,
                stt_latency_ms=stt_latency_ms,
            )

        # 1. Управление режимом wake-word голосом
        if re.search(r"(?:отключи|выключи|убери)\s+(?:активацию|имя|драйви)", t):
            return make("WAKE_WORD_OFF")
        if re.search(r"(?:включи|верни)\s+(?:активацию|имя|драйви)", t):
            return make("WAKE_WORD_ON")

        # 2. Сброс фильтров
        if re.search(r"(?:сброс|убер|сним|очист)\w*\s+(?:фильтр|ограничен|услов)|показывай\s+все|без\s+фильтров", t):
            return make("RESET_FILTERS")

        # 3. Исключение зон / направлений (проверяем ДО "беру", чтобы "в область не беру" не сработало как ACCEPT)
        if re.search(r"(?:в\s+област\w*|за\s+город)\s+не\s+(?:беру|поеду|еду)|без\s+област\w*|не\s+предлагай\s+в\s+област", t):
            return make("EXCLUDE_ZONE", "область")
        zone_excl = re.search(r"(?:исключи|убери|не\s+бери|кроме)\s+(?:зон\w*\s*)?(\d+)", t)
        if zone_excl:
            return make("EXCLUDE_ZONE", int(zone_excl.group(1)))

        # 4. Фильтр минимальной цены ("только от 300 рублей", "минимум 350", "дешевле 250 не предлагай")
        min_price = re.search(r"(?:только\s+от|минимум|цена\s+от|не\s+дешевле|дешевле)\s*(\d+(?:\.\d+)?)", t)
        if min_price:
            return make("SET_MIN_PRICE", int(float(min_price.group(1))))

        # 5. Фильтр максимального расстояния подачи ("не дальше 3 км", "подача до 1500 метров")
        max_dist = re.search(r"(?:не\s+дальше|до|максимум|радиус|ближе)\s*(\d+(?:\.\d+)?)\s*(км|километр\w*|м|метр\w*)?", t)
        if max_dist:
            val = float(max_dist.group(1))
            unit = max_dist.group(2) or ""
            # Если указаны метры или число >= 50 (например "не дальше 500"), переводим в км
            if unit.startswith("м") or val >= 50:
                val = round(val / 1000.0, 2)
            return make("SET_MAX_DIST", val)

        # 6. Ставка с ценой ("поставь 200", "ставь 450", "предложи 300", "за 400")
        bid_match = re.search(r"(?:поставь|ставь|предложи|ставка|давай\s+за|за)\s*(\d+(?:\.\d+)?)", t)
        if not bid_match:
            bid_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:рубл\w*\s*)?(?:поставь|ставь|предложи)", t)
        if bid_match:
            return make("BID", int(float(bid_match.group(1))))

        # 7. Пропуск / отказ от заказа
        if re.search(r"\b(?:пропусти|пропускай|дальше|следующий|отклони|отказ|мимо|скип|не\s+беру|не\s+надо)\b", t):
            return make("SKIP")

        # 8. Принятие заказа по цене пассажира
        if re.search(r"\b(?:прими|принимай|бери|беру|забирай|согласен|поехали|да)\b", t):
            return make("ACCEPT")

        # 9. Вопросы по смене и спросу
        if re.search(r"сколько\s+(?:я\s+)?(?:заработал|вышло|денег)|заработок|выручка", t):
            return make("QUERY_EARNINGS")
        if re.search(r"где\s+(?:сейчас\s+)?(?:больше\s+)?заказ|куда\s+(?:поехать|сместиться|встать)|где\s+спрос", t):
            return make("QUERY_DEMAND")
        if re.search(r"сколько\s+(?:поездок|заказов|я\s+на\s+линии)|статистик|перерыв|устал", t):
            return make("QUERY_STATS")

        # 10. Статус пассажира в салоне
        if re.search(r"пассажир\s+в\s+салоне|я\s+с\s+пассажиром|посадил|тихий\s+режим|не\s+мешай", t):
            return make("PASSENGER_IN")
        if re.search(r"пассажир\s+вышел|я\s+свободен|высадил|завершил\s+поездку|включи\s+звук", t):
            return make("PASSENGER_OUT")

        return make("UNKNOWN")


class ContinuousVoiceAssistant:
    # Варианты, как GigaAM может распознать слово "драйви"
    WAKE_WORD_PATTERN = re.compile(
        r"^(?:драйви|драйв\s*и|драйвер|драйвы|драйв|трайви|drivee)[,\s]*",
        re.IGNORECASE,
    )

    def __init__(
        self,
        model_name: str = "v2_ctc",
        use_wake_word: bool = True,
        wake_window_s: float = 6.0,
        device: Optional[str] = None,
        sample_rate: int = 16000,
    ):
        self.sample_rate = sample_rate
        self.use_wake_word = use_wake_word
        self.wake_window_s = wake_window_s
        self.awake_until = 0.0
        self.is_running = False

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print(f"[STT] Загрузка GigaAM ({model_name}) на {self.device}...")
        self.model = gigaam.load_model(model_name)
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.device)

        # Прогрев модели
        dummy = np.zeros(self.sample_rate, dtype=np.float32)
        with torch.inference_mode():
            self.model.transcribe(dummy)
        print(f"[STT] Готов к работе. Режим активации по слову 'Драйви': {'ВКЛ' if self.use_wake_word else 'ВЫКЛ'}")

    def set_wake_word_mode(self, enabled: bool):
        """Позволяет программно или из UI включать/отключать ожидание слова 'Драйви'."""
        self.use_wake_word = enabled
        self.awake_until = 0.0
        print(f"[STT] Ожидание слова 'Драйви': {'ВКЛЮЧЕНО' if enabled else 'ОТКЛЮЧЕНО'}")

    def _transcribe(self, audio: np.ndarray) -> tuple[str, str, float]:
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
            has_wake = bool(self.WAKE_WORD_PATTERN.match(norm_text))

            if has_wake:
                # Убираем слово "драйви" из начала фразы
                clean_text = self.WAKE_WORD_PATTERN.sub("", norm_text).strip()
                if not clean_text:
                    # Водитель сказал только "Драйви" — открываем окно ожидания команды на 6 сек
                    self.awake_until = now + self.wake_window_s
                    print(f"[WakeWord] Активирован ('{raw_text}'). Жду команду {self.wake_window_s:.0f} сек...")
                    return None
                self.awake_until = 0.0
            elif now <= self.awake_until:
                # Команда сказана сразу после слова "Драйви" в пределах активного окна
                self.awake_until = 0.0
            else:
                # Фоновая речь без слова "Драйви" — игнорируем
                print(f"[Игнор без 'Драйви'] {raw_text}")
                return None

        cmd = CommandParser.parse(
            clean_text=clean_text,
            raw_text=raw_text,
            driver_end_ts=driver_end_ts_str,
            stt_latency_ms=latency_ms,
        )

        # Позволяем переключать режим wake-word самой голосовой командой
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
        """
        Бесконечный цикл прослушивания микрофона.
        При распознавании команды вызывает callback `on_command(cmd)`.
        """
        chunk_duration = 0.05  # 50 мс
        chunk_samples = int(self.sample_rate * chunk_duration)
        silence_chunks_limit = int(silence_duration_s / chunk_duration)
        max_chunks = int(max_phrase_s / chunk_duration)

        # Предбуфер на 150 мс (3 чанка), чтобы не обрезать начало слова "драйви" / "прими"
        pre_roll = deque(maxlen=3)
        frames = []
        speech_started = False
        silent_chunks = 0
        last_speech_ts = datetime.now()

        self.is_running = True
        print("\n[Микрофон активен] Говорите... (Нажмите Ctrl+C для остановки)\n")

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

                    # Если пауза после речи достигла порога или фраза слишком длинная — распознаем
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


# --- Пример запуска ---
def handle_driver_command(cmd: DriverCommand):
    """Сюда подключается логика вашего помощника и запись в log.csv."""
    print(
        f"✅ КОМАНДА: {cmd.intent:<15} | "
        f"Параметр: {str(cmd.value):<8} | "
        f"Сказано: '{cmd.raw_text}' | "
        f"STT: {cmd.stt_latency_ms} мс | "
        f"real_ts: {cmd.driver_end_ts}"
    )


if __name__ == "__main__":
    # Поставьте use_wake_word=False, если нужно реагировать на команды без слова "Драйви"
    assistant = ContinuousVoiceAssistant(
        model_name="v2_ctc",
        use_wake_word=True,
    )

    assistant.listen_forever(
        on_command=handle_driver_command,
        silence_threshold=0.015,
    )