import re
import time
from collections import deque
from datetime import datetime
from typing import Any, Callable, Optional, Tuple

import gigaam
import gigaam.model
import gigaam.preprocess
import numpy as np
import sounddevice as sd
import torch

from models import DriverCommand, ValidationRules
from stt.matcher import FuzzyMatcher
from stt.normalizer import RussianNumberNormalizer
from stt.parser import FuzzyCommandParser
from stt.templates import FILLER_PREFIXES, WAKE_CANDIDATES

# Загрузка аудио из RAM напрямую для GigaAM
_orig_load_audio = gigaam.preprocess.load_audio


def _fast_load_audio(audio_input, sr: int = 16000):
    if isinstance(audio_input, np.ndarray):
        return torch.from_numpy(audio_input).float()
    if isinstance(audio_input, torch.Tensor):
        return audio_input.float()
    return _orig_load_audio(audio_input, sr=sr)


gigaam.preprocess.load_audio = _fast_load_audio
gigaam.model.load_audio = _fast_load_audio


class ContinuousVoiceAssistant:
    def __init__(
        self,
        model_name: str = "v2_ctc",
        use_wake_word: bool = False,
        wake_window_s: float = 6.0,
        wake_similarity: float = 75.0,
        cmd_similarity: float = 75.0,
        rules: Optional[ValidationRules] = None,
        device: Optional[str] = None,
        sample_rate: int = 16000,
        tts_ref: Optional[Any] = None,
        allow_sim_controls: bool = False,
    ):
        self.sample_rate = sample_rate
        self.use_wake_word = use_wake_word
        self.wake_window_s = wake_window_s
        self.wake_similarity = wake_similarity
        self.cmd_similarity = cmd_similarity
        self.rules = rules or ValidationRules()
        self.tts_ref = tts_ref
        self.allow_sim_controls = bool(allow_sim_controls)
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

    def set_wake_word_mode(self, enabled: bool) -> None:
        self.use_wake_word = enabled
        self.awake_until = 0.0
        print(f"[STT] Режим активации по слову 'Драйви': {'ВКЛЮЧЁН' if enabled else 'ОТКЛЮЧЁН'}")

    def _match_and_strip_wake_word(self, norm_text: str) -> Tuple[bool, float, str]:
        """Проверяет первые слова фразы на схожесть с 'Драйви' в процентах."""
        words = re.findall(r"\d+\.\d+|\w+", norm_text.lower())
        if not words:
            return False, 0.0, norm_text

        idx = 0
        while idx < len(words) and words[idx] in FILLER_PREFIXES:
            idx += 1

        if idx >= len(words):
            return False, 0.0, norm_text

        candidates_to_test = [(words[idx], idx + 1)]
        if idx + 1 < len(words):
            candidates_to_test.append((f"{words[idx]} {words[idx + 1]}", idx + 2))

        best_wake_score = 0.0
        best_cut_idx = idx

        for spoken_chunk, cut_idx in candidates_to_test:
            for wake_ref in WAKE_CANDIDATES:
                score = FuzzyMatcher.similarity_percent(spoken_chunk, wake_ref)
                if score > best_wake_score:
                    best_wake_score = score
                    best_cut_idx = cut_idx

        if best_wake_score >= self.wake_similarity:
            remaining = " ".join(words[best_cut_idx:]).strip()
            return True, best_wake_score, remaining

        return False, best_wake_score, " ".join(words[idx:]).strip()

    def _apply_wake_toggle(self, cmd: DriverCommand) -> None:
        if cmd.intent == "WAKE_WORD_OFF":
            self.set_wake_word_mode(False)
        elif cmd.intent == "WAKE_WORD_ON":
            self.set_wake_word_mode(True)
        elif cmd.intent == "COMMAND_CHAIN" and isinstance(cmd.value, list):
            for sub in cmd.value:
                self._apply_wake_toggle(sub)

    def _transcribe(self, audio: np.ndarray) -> Tuple[str, str, float]:
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.transcribe(audio)
            raw_text = (out.text if hasattr(out, "text") else str(out)).strip()
        norm_text = RussianNumberNormalizer.normalize(raw_text)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return raw_text, norm_text, latency_ms

    def process_text_command(self, text: str) -> Optional[DriverCommand]:
        """Выполняет команду напрямую из текста (например, из интерфейса или консоли)."""
        now_dt = datetime.now()
        end_ts_str = now_dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        norm_text = RussianNumberNormalizer.normalize(text)
        if not norm_text:
            return None
        has_wake, _, remaining = self._match_and_strip_wake_word(norm_text)
        clean_text = remaining if (has_wake and remaining) else (remaining or norm_text)
        cmd = FuzzyCommandParser.parse(
            clean_text=clean_text,
            raw_text=text.strip(),
            driver_end_ts=end_ts_str,
            stt_latency_ms=0.0,
            min_similarity=self.cmd_similarity,
            rules=self.rules,
            allow_sim_controls=self.allow_sim_controls,
        )
        self._apply_wake_toggle(cmd)
        return cmd

    def _process_utterance(self, audio: np.ndarray, end_ts: datetime) -> Optional[DriverCommand]:
        raw_text, norm_text, latency_ms = self._transcribe(audio)
        if not norm_text:
            return None

        print(f"🎙️ [Услышано] '{raw_text}' -> нормализовано: '{norm_text}' (STT: {latency_ms} мс)")

        driver_end_ts_str = end_ts.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        has_wake, wake_score, remaining_text = self._match_and_strip_wake_word(norm_text)

        if self.use_wake_word:
            now = time.time()
            if has_wake:
                clean_text = remaining_text
                if not clean_text:
                    self.awake_until = now + self.wake_window_s
                    print(
                        f"🔔 [Wake-word {wake_score}%] Ассистент активирован ('{raw_text}'). "
                        f"Ожидаю команду {self.wake_window_s:.0f} сек..."
                    )
                    return None
                self.awake_until = 0.0
            elif now <= self.awake_until:
                clean_text = remaining_text or norm_text
                self.awake_until = 0.0
            else:
                print(
                    f"⏭️ [Пропуск фразы] Нет слова 'Драйви' (схожесть {wake_score}% < {self.wake_similarity}%): '{raw_text}'"
                )
                return None
        else:
            if has_wake and not remaining_text:
                return None
            clean_text = remaining_text or norm_text

        cmd = FuzzyCommandParser.parse(
            clean_text=clean_text,
            raw_text=raw_text,
            driver_end_ts=driver_end_ts_str,
            stt_latency_ms=latency_ms,
            min_similarity=self.cmd_similarity,
            rules=self.rules,
            allow_sim_controls=self.allow_sim_controls,
        )
        self._apply_wake_toggle(cmd)
        return cmd

    def listen_forever(
        self,
        on_command: Callable[[DriverCommand], None],
        silence_threshold: float = 0.015,
        silence_duration_s: float = 0.35,
        max_phrase_s: float = 6.5,
        min_speech_s: float = 0.20,
    ) -> None:
        chunk_duration = 0.05
        chunk_samples = int(self.sample_rate * chunk_duration)
        silence_chunks_limit = max(2, int(round(silence_duration_s / chunk_duration)))
        min_speech_chunks = max(1, int(round(min_speech_s / chunk_duration)))
        max_chunks = int(max_phrase_s / chunk_duration)

        pre_roll = deque(maxlen=4)
        frames = []
        speech_started = False
        speech_chunks = 0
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

                    tts_busy = bool(self.tts_ref is not None and getattr(self.tts_ref, "is_speaking", False))
                    # Защита от самопрослушивания: пока говорит TTS, требуем повышенную громкость (перебивание)
                    active_threshold = silence_threshold * 2.6 if (tts_busy and not speech_started) else silence_threshold

                    if rms > active_threshold:
                        if not speech_started:
                            if tts_busy and hasattr(self.tts_ref, "stop"):
                                self.tts_ref.stop()
                            speech_started = True
                            speech_chunks = 0
                            frames.extend(pre_roll)
                        speech_chunks += 1
                        silent_chunks = 0
                        last_speech_ts = datetime.now()
                        frames.append(chunk_1d)
                    else:
                        if not speech_started:
                            if not tts_busy:
                                pre_roll.append(chunk_1d)
                        else:
                            frames.append(chunk_1d)
                            silent_chunks += 1

                    if speech_started and (silent_chunks >= silence_chunks_limit or len(frames) >= max_chunks):
                        audio = np.concatenate(frames)
                        valid_speech = speech_chunks >= min_speech_chunks
                        frames.clear()
                        speech_started = False
                        speech_chunks = 0
                        silent_chunks = 0

                        if valid_speech:
                            cmd = self._process_utterance(audio, last_speech_ts)
                            if cmd is not None:
                                on_command(cmd)

        except KeyboardInterrupt:
            self.is_running = False
            print("\n[STT] Прослушивание остановлено.")
        except Exception as exc:
            self.is_running = False
            print(f"\n[STT] Ошибка микрофона: {exc}. Работайте через веб-интерфейс или проверьте аудиоустройство.")
