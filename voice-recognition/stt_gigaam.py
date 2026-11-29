import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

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
class STTResult:
    raw_text: str          # Исходный текст от GigaAM ("ставь четыреста пятьдесят")
    normalized_text: str   # Текст с числами ("ставь 450")
    driver_end_ts: str     # Точное время окончания речи водителя для log.csv
    latency_ms: float      # Задержка распознавания в миллисекундах


class RussianNumberNormalizer:
    """Переводит числительные из вывода GigaAM (словами) в цифры для NLU."""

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
        tokens = re.findall(r"\w+|[^\w\s]", text.lower(), re.UNICODE)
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

        return " ".join(result)


class GigaAMRecognizer:
    def __init__(self, model_name: str = "v2_ctc", device: Optional[str] = None, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print(f"[STT] Загрузка модели GigaAM ({model_name}) на {self.device}...")
        self.model = gigaam.load_model(model_name)
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.device)

        self._warmup()
        print("[STT] Модель прогрета и готова к работе.")

    def _warmup(self):
        """Прогрев графа PyTorch, чтобы первая команда на демо не тормозила."""
        dummy_audio = np.zeros(self.sample_rate, dtype=np.float32)
        self.transcribe_array(dummy_audio, end_ts=datetime.now())

    def transcribe_array(self, audio: np.ndarray, end_ts: Optional[datetime] = None) -> STTResult:
        """Распознает numpy-массив (float32, 16kHz mono) напрямую в RAM."""
        if end_ts is None:
            end_ts = datetime.now()

        t0 = time.perf_counter()

        with torch.inference_mode():
            out = self.model.transcribe(audio)
            raw_text = (out.text if hasattr(out, "text") else str(out)).strip()

        norm_text = RussianNumberNormalizer.normalize(raw_text)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return STTResult(
            raw_text=raw_text,
            normalized_text=norm_text,
            driver_end_ts=end_ts.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            latency_ms=round(latency_ms, 1),
        )

    def listen_with_vad(
        self,
        silence_threshold: float = 0.015,
        silence_duration_s: float = 0.45,
        max_duration_s: float = 6.0,
    ) -> Optional[STTResult]:
        """
        Записывает фразу с микрофона: ждет начала речи, а после паузы 0.45 с
        останавливает запись, фиксирует real_ts и запускает распознавание.
        """
        chunk_duration = 0.05
        chunk_samples = int(self.sample_rate * chunk_duration)
        silence_chunks_limit = int(silence_duration_s / chunk_duration)
        max_chunks = int(max_duration_s / chunk_duration)

        frames = []
        speech_started = False
        silent_chunks = 0
        last_speech_ts = datetime.now()

        with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32") as stream:
            for _ in range(max_chunks):
                chunk, _ = stream.read(chunk_samples)
                chunk_1d = chunk.flatten()
                rms = float(np.sqrt(np.mean(chunk_1d ** 2)))

                if rms > silence_threshold:
                    speech_started = True
                    silent_chunks = 0
                    last_speech_ts = datetime.now()
                    frames.append(chunk_1d)
                elif speech_started:
                    frames.append(chunk_1d)
                    silent_chunks += 1
                    if silent_chunks >= silence_chunks_limit:
                        break

        if not frames:
            return None

        audio = np.concatenate(frames)
        return self.transcribe_array(audio, end_ts=last_speech_ts)


if __name__ == "__main__":
    stt = GigaAMRecognizer(model_name="v2_ctc")

    print("\nСкажите команду (например: 'ставь четыреста пятьдесят' или 'не дальше три километра')...")
    res = stt.listen_with_vad()

    if res:
        print(f"Распознано (raw):  {res.raw_text}")
        print(f"Для NLU (norm):    {res.normalized_text}")
        print(f"real_ts (driver):  {res.driver_end_ts}")
        print(f"Время STT:         {res.latency_ms} мс")