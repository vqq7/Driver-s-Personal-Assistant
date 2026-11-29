"""
asr.py - потоковое распознавание речи водителя (компонент 1).

Цепочка: микрофон -> webrtcvad (границы фразы) -> Vosk (малая русская модель,
словарь ограничен командами) -> Utterance(text, speech_end_ts) -> parse().

Ключевое для баллов:
  * speech_end_ts - реальное время ПОСЛЕДНЕГО звукового кадра. Именно его пишем в
    log.csv как real_ts водителя (от него считается скорость ответа).
  * свой детектор конца фразы (300 мс тишины) быстрее встроенного в Vosk (~0.5-1 с).
  * pause()/resume(): отключать микрофон на время озвучки помощника (чтобы он не
    слышал сам себя) и в тихом режиме при пассажире.

Запуск проверки:   python asr.py --model models/vosk-model-small-ru-0.22
Без микрофона:     python asr.py --text      (вводишь фразы с клавиатуры)
Из файла:          python asr.py --model ... --wav phrase.wav
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import queue
import sys
import threading
import time
import wave
from array import array
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

from commands import grammar_words, parse

SAMPLE_RATE = 16000
FRAME_MS = 30                                   # webrtcvad принимает 10/20/30 мс
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 480
PREROLL_FRAMES = 10                             # 300 мс до начала речи, чтобы не резать первый звук


@dataclass
class Utterance:
    text: str
    speech_start_ts: float   # time.time()
    speech_end_ts: float     # time.time() последнего звукового кадра = real_ts водителя в логе
    recognized_ts: float     # когда распознавание закончилось

    @property
    def asr_latency_ms(self) -> float:
        return (self.recognized_ts - self.speech_end_ts) * 1000


def fmt_real_ts(ts: float) -> str:
    """Формат для колонки real_ts в log.csv: 2025-01-31 18:05:03.412"""
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def resolve_model_path(path: str) -> str:
    """Находит папку, в которой реально лежат файлы модели Vosk (am/, conf/, graph/).

    Ищет: путь как есть, рядом со скриптом, и на один уровень глубже
    (частая проблема: после распаковки zip получается двойная вложенность).
    """
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    bases = [path, os.path.join(here, path)]
    for base in bases:
        if not os.path.isdir(base):
            continue
        if os.path.isdir(os.path.join(base, "am")):
            return os.path.abspath(base)
        for name in sorted(os.listdir(base)):
            sub = os.path.join(base, name)
            if os.path.isdir(os.path.join(sub, "am")):
                return os.path.abspath(sub)
    raise FileNotFoundError(
        f"Модель Vosk не найдена по пути '{path}'.\n"
        f"  Скачай vosk-model-small-ru-0.22 с https://alphacephei.com/vosk/models,\n"
        f"  распакуй так, чтобы внутри папки модели лежали am, conf, graph,\n"
        f"  и укажи путь: python asr.py --model \"C:\\путь\\к\\vosk-model-small-ru-0.22\"\n"
        f"  Искал в: {[os.path.abspath(b) for b in bases]}"
    )


def _rms(frame: bytes) -> float:
    arr = array("h")
    arr.frombytes(frame)
    return math.sqrt(sum(x * x for x in arr) / len(arr)) if arr else 0.0


def _clean(text: str) -> str:
    return " ".join(w for w in text.split() if w != "[unk]")


class VoiceListener:
    """Слушает микрофон и вызывает on_utterance(Utterance) после каждой фразы.

    on_utterance вызывается из рабочего потока: обработчик должен быть быстрым
    (парсинг + постановка ответа в очередь TTS), без тяжёлых вычислений.
    """

    def __init__(
        self,
        on_utterance: Callable[[Utterance], None],
        model_path: str = "models/vosk-model-small-ru-0.22",
        use_grammar: bool = True,
        vad_level: int = 2,          # 0..3, выше = агрессивнее отсекает шум
        end_silence_ms: int = 300,   # тишина = конец фразы (компромисс скорость/обрезание)
        min_speech_ms: int = 150,    # короче - считаем шумом
        max_utterance_s: float = 6.0,
        device: Optional[int] = None,
        min_conf: float = 0.5,        # средняя уверенность слов; ниже - отбрасываем
        max_unk_ratio: float = 0.3,   # доля [unk] в фразе; больше - это не команда
        min_rms: float = 250.0,       # минимальная громкость речи (int16), тише - фон
        min_voiced_ratio: float = 0.5,  # доля речевых кадров внутри фразы (отсекает щелчки/музыку)
        debug: bool = False,
    ):
        import webrtcvad
        from vosk import Model, SetLogLevel

        SetLogLevel(-1)
        self.on_utterance = on_utterance
        self.model = Model(resolve_model_path(model_path))
        self.use_grammar = use_grammar
        self.vad = webrtcvad.Vad(vad_level)
        self.end_silence_ms = end_silence_ms
        self.min_speech_ms = min_speech_ms
        self.max_utterance_s = max_utterance_s
        self.device = device
        self.min_conf = min_conf
        self.max_unk_ratio = max_unk_ratio
        self.min_rms = min_rms
        self.min_voiced_ratio = min_voiced_ratio
        self.debug = debug
        self._rec = self._new_recognizer()
        self._q: "queue.Queue[tuple[bytes, float]]" = queue.Queue()
        self._enabled = threading.Event()
        self._enabled.set()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stream = None

    # --- Vosk ------------------------------------------------------------
    def _new_recognizer(self):
        from vosk import KaldiRecognizer

        if self.use_grammar:
            rec = KaldiRecognizer(self.model, SAMPLE_RATE, json.dumps(grammar_words(), ensure_ascii=False))
        else:
            rec = KaldiRecognizer(self.model, SAMPLE_RATE)
        rec.SetWords(True)  # нужны уверенности по словам
        return rec

    # --- управление ------------------------------------------------------
    def start(self) -> None:
        import sounddevice as sd

        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self._stream = sd.RawInputStream(
            samplerate=SAMPLE_RATE, blocksize=FRAME_SAMPLES, dtype="int16",
            channels=1, device=self.device, callback=self._audio_cb,
        )
        self._stream.start()

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
        if self._thread is not None:
            self._thread.join(timeout=1)

    def pause(self) -> None:
        """Микрофон выключен (идёт озвучка помощника / тихий режим)."""
        self._enabled.clear()

    def resume(self) -> None:
        self._drain()
        self._enabled.set()

    def _drain(self) -> None:
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass

    # --- аудио -----------------------------------------------------------
    def _audio_cb(self, indata, frames, time_info, status) -> None:
        if self._enabled.is_set():
            self._q.put((bytes(indata), time.time()))

    def _worker(self) -> None:
        preroll: collections.deque = collections.deque(maxlen=PREROLL_FRAMES)
        in_speech = False
        consecutive = 0               # подряд идущих речевых кадров до старта фразы
        onset_rms: list = []
        voiced = span = since_start = 0
        rms_sum = 0.0
        start_t = last_voice_t = 0.0

        while self._running:
            try:
                frame, t = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if len(frame) != FRAME_SAMPLES * 2:
                continue
            is_speech = self.vad.is_speech(frame, SAMPLE_RATE)

            if not in_speech:
                preroll.append(frame)
                if is_speech:
                    consecutive += 1
                    onset_rms.append(_rms(frame))
                else:
                    consecutive = 0
                    onset_rms.clear()
                if consecutive >= 4:  # ~120 мс речи подряд = началась фраза
                    in_speech = True
                    start_t = last_voice_t = t
                    voiced = span = since_start = consecutive
                    rms_sum = sum(onset_rms)
                    for f in preroll:
                        self._rec.AcceptWaveform(f)
                    preroll.clear()
                    onset_rms.clear()
                continue

            self._rec.AcceptWaveform(frame)
            since_start += 1
            if is_speech:
                voiced += 1
                span = since_start
                rms_sum += _rms(frame)
                last_voice_t = t
            silence_ms = (t - last_voice_t) * 1000
            if silence_ms >= self.end_silence_ms or (t - start_t) > self.max_utterance_s:
                self._finish(start_t, last_voice_t, voiced, span, rms_sum / max(voiced, 1))
                in_speech, consecutive, voiced = False, 0, 0
                onset_rms.clear()

    def _finish(self, start_t: float, end_t: float, voiced: int, span: int, rms_mean: float) -> None:
        res = json.loads(self._rec.FinalResult())
        try:
            self._rec.Reset()
        except Exception:
            self._rec = self._new_recognizer()

        raw = res.get("text", "")
        words = raw.split()
        unk = sum(1 for w in words if w == "[unk]")
        text = _clean(raw)
        confs = [w.get("conf", 1.0) for w in res.get("result", []) if w.get("word") != "[unk]"]
        conf = sum(confs) / len(confs) if confs else 0.0
        ratio = voiced / max(span, 1)

        reasons = []
        if voiced * FRAME_MS < self.min_speech_ms:
            reasons.append("слишком коротко")
        if not text:
            reasons.append("пусто")
        if words and unk / len(words) > self.max_unk_ratio:
            reasons.append(f"много [unk] ({unk}/{len(words)})")
        if conf < self.min_conf:
            reasons.append(f"conf {conf:.2f} < {self.min_conf}")
        if rms_mean < self.min_rms:
            reasons.append(f"тихо rms {rms_mean:.0f} < {self.min_rms:.0f}")
        if ratio < self.min_voiced_ratio:
            reasons.append(f"прерывисто {ratio:.2f} < {self.min_voiced_ratio}")

        if self.debug:
            status = "ОТБРОШЕНО: " + "; ".join(reasons) if reasons else "ok"
            print(f"  [debug] raw='{raw}' conf={conf:.2f} rms={rms_mean:.0f} "
                  f"voiced={ratio:.2f} dur={voiced * FRAME_MS}мс -> {status}")
        if reasons:
            return
        self.on_utterance(Utterance(text, start_t, end_t, time.time()))

    # --- офлайн-проверка по wav -------------------------------------------
    def transcribe_wav(self, path: str) -> str:
        """16 кГц, моно, 16 бит. Удобно для замера точности без микрофона."""
        with wave.open(path, "rb") as wf:
            assert wf.getframerate() == SAMPLE_RATE and wf.getnchannels() == 1 and wf.getsampwidth() == 2, \
                "нужен wav 16 кГц, моно, 16 бит (ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav)"
            rec = self._new_recognizer()
            while True:
                data = wf.readframes(4000)
                if not data:
                    break
                rec.AcceptWaveform(data)
            return _clean(json.loads(rec.FinalResult()).get("text", ""))


# ---------------------------------------------------------------------------
# Простой CLI для проверки
# ---------------------------------------------------------------------------
def _print_cmd(text: str, speech_end_ts: Optional[float] = None, asr_ms: Optional[float] = None) -> None:
    cmd = parse(text)
    fields = {k: v for k, v in vars(cmd).items() if k not in ("intent", "text") and v is not None}
    lat = f"  [ASR {asr_ms:.0f} мс]" if asr_ms is not None else ""
    ts = f"{fmt_real_ts(speech_end_ts)} " if speech_end_ts else ""
    print(f"{ts}«{text}» -> {cmd.intent.value} {fields}{lat}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/vosk-model-small-ru-0.22")
    ap.add_argument("--no-grammar", action="store_true", help="свободный словарь вместо ограниченного")
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--wav", help="распознать wav-файл и выйти")
    ap.add_argument("--debug", action="store_true", help="показывать сырой текст, conf, громкость и причину отбраковки")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--min-rms", type=float, default=250.0)
    ap.add_argument("--vad", type=int, default=2, help="агрессивность VAD 0..3")
    ap.add_argument("--silence", type=int, default=300, help="мс тишины = конец фразы")
    ap.add_argument("--text", action="store_true", help="режим без микрофона: фразы с клавиатуры")
    args = ap.parse_args()

    if args.text:
        print("Вводи фразы (Ctrl+C для выхода):")
        for line in sys.stdin:
            _print_cmd(line.strip())
        return
    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    def on_utt(u: Utterance) -> None:
        _print_cmd(u.text, u.speech_end_ts, u.asr_latency_ms)

    vl = VoiceListener(on_utt, model_path=args.model, use_grammar=not args.no_grammar, device=args.device,
                       min_conf=args.min_conf, min_rms=args.min_rms, vad_level=args.vad,
                       end_silence_ms=args.silence, debug=args.debug)
    if args.wav:
        _print_cmd(vl.transcribe_wav(args.wav))
        return
    vl.start()
    print("Слушаю. Скажи: «ставь четыреста», «не дальше трёх километров», «пропусти»... (Ctrl+C)")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        vl.stop()


if __name__ == "__main__":
    main()
