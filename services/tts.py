import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Optional


class FastLocalTTS:
    """
    Локальный синтез речи (< 60 мс до старта).
    На Windows использует SAPI5 SpVoice с резервным переключением на System.Speech / pyttsx3.
    """

    SVS_FLAGS_ASYNC = 1
    SVS_FLAG_PURGE_BEFORE_SPEAK = 2
    SPEAKING_TAIL_SEC = 0.15
    _STOP_SENTINEL = object()

    def __init__(self, rate: int = 215):
        self.rate = rate
        self._queue: queue.Queue = queue.Queue()
        self._cancel_event = threading.Event()
        self._speaking_active = threading.Event()
        self._speaking_until: float = 0.0
        self._worker = threading.Thread(target=self._tts_loop, daemon=True)
        self._worker.start()

    @property
    def is_speaking(self) -> bool:
        return self._speaking_active.is_set() or (time.monotonic() < self._speaking_until)

    def _sapi_rate(self) -> int:
        return max(-10, min(10, round((self.rate - 175) / 20)))

    def _create_win_sapi_voice(self):
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pass

        try:
            import win32com.client
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            voice.Rate = self._sapi_rate()
            voice.Volume = 100
            return voice
        except Exception:
            pass

        try:
            import comtypes.client
            voice = comtypes.client.CreateObject("SAPI.SpVoice")
            voice.Rate = self._sapi_rate()
            voice.Volume = 100
            return voice
        except Exception:
            return None

    def _speak_with_win_sapi(self, voice, text: str) -> None:
        voice.Speak(text, self.SVS_FLAGS_ASYNC | self.SVS_FLAG_PURGE_BEFORE_SPEAK)
        while True:
            done = voice.WaitUntilDone(30)
            if done:
                break
            if self._cancel_event.is_set() or not self._queue.empty():
                voice.Speak("", self.SVS_FLAGS_ASYNC | self.SVS_FLAG_PURGE_BEFORE_SPEAK)
                break

    def _speak_with_pyttsx3_fresh(self, text: str) -> None:
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pass
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        engine.say(text)
        engine.runAndWait()
        try:
            engine.stop()
        except Exception:
            pass

    def _start_ps_fallback(self) -> Optional[subprocess.Popen]:
        if sys.platform != "win32":
            return None
        try:
            ps_script = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Rate = {self._sapi_rate()}; "
                "while ($line = [Console]::In.ReadLine()) { $s.Speak($line) }"
            )
            return subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
            )
        except Exception:
            return None

    def _tts_loop(self) -> None:
        sapi_voice = self._create_win_sapi_voice() if sys.platform == "win32" else None
        ps_proc: Optional[subprocess.Popen] = None

        if sys.platform == "win32":
            if sapi_voice is not None:
                print("[TTS] Инициализирован прямой движок Windows SAPI5 SpVoice.")
            else:
                ps_proc = self._start_ps_fallback()
                if ps_proc is not None:
                    print("[TTS] Инициализирован движок Windows System.Speech.")

        while True:
            text = self._queue.get()
            if text is None:
                break
            if text is self._STOP_SENTINEL:
                self._cancel_event.clear()
                self._speaking_active.clear()
                self._speaking_until = 0.0
                if sapi_voice is not None:
                    try:
                        sapi_voice.Speak("", self.SVS_FLAGS_ASYNC | self.SVS_FLAG_PURGE_BEFORE_SPEAK)
                    except Exception:
                        pass
                continue
            if self._cancel_event.is_set():
                continue

            self._speaking_active.set()
            try:
                if sapi_voice is not None:
                    self._speak_with_win_sapi(sapi_voice, text)
                elif ps_proc is not None and ps_proc.poll() is None and ps_proc.stdin is not None:
                    safe_line = " ".join(str(text).splitlines()).strip()
                    ps_proc.stdin.write(safe_line + "\n")
                    ps_proc.stdin.flush()
                else:
                    self._speak_with_pyttsx3_fresh(text)
            except Exception as exc:
                print(f"[TTS] Ошибка озвучки '{text}': {exc}. Переключаюсь на резервный движок...")
                sapi_voice = self._create_win_sapi_voice() if sys.platform == "win32" else None
                try:
                    if sapi_voice is not None:
                        self._speak_with_win_sapi(sapi_voice, text)
                    else:
                        self._speak_with_pyttsx3_fresh(text)
                except Exception as exc2:
                    print(f"[TTS] Повторная ошибка озвучки: {exc2}")
            finally:
                self._speaking_active.clear()
                if not self._cancel_event.is_set():
                    self._speaking_until = time.monotonic() + self.SPEAKING_TAIL_SEC

    def stop(self) -> None:
        """Немедленно прерывает текущую речь и очищает очередь озвучки."""
        self._cancel_event.set()
        self._speaking_active.clear()
        self._speaking_until = 0.0
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(self._STOP_SENTINEL)

    def speak(self, text: str, allow_audio: bool = True) -> str:
        """Ставит новую фразу в очередь озвучки и возвращает real_ts старта."""
        clean = " ".join(str(text or "").split())
        real_start_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        if not clean or not allow_audio:
            return real_start_ts
        self._cancel_event.clear()
        self._speaking_until = time.monotonic() + self.SPEAKING_TAIL_SEC
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        self._queue.put(clean)
        return real_start_ts
