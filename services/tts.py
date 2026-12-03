import queue
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Optional


class FastLocalTTS:
    """
    Локальный синтез речи (< 60 мс до старта).
    - Windows: прямой SAPI5 SpVoice с резервом System.Speech / pyttsx3.
    - macOS: системная утилита `say`.
    - Linux: `espeak-ng` / `espeak` / `spd-say` с резервом pyttsx3.
    Поддерживает приоритетное прерывание (interrupt=True) для ответов водителю
    и защиту от наложения для анонсов заказов (interrupt=False).
    """

    SVS_FLAGS_ASYNC = 1
    SVS_FLAG_PURGE_BEFORE_SPEAK = 2
    SPEAKING_TAIL_SEC = 0.12
    _STOP_SENTINEL = object()

    def __init__(self, rate: int = 215):
        self.rate = rate
        self._queue: queue.Queue = queue.Queue()
        self._cancel_event = threading.Event()
        self._speaking_active = threading.Event()
        self._speaking_until: float = 0.0
        self._active_proc_lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen] = None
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

    def _detect_unix_cmd(self):
        if sys.platform == "darwin" and shutil.which("say"):
            return lambda txt: ["say", "-r", str(max(160, min(260, self.rate))), txt]
        if shutil.which("espeak-ng"):
            return lambda txt: ["espeak-ng", "-v", "ru", "-s", str(max(150, min(240, self.rate))), txt]
        if shutil.which("espeak"):
            return lambda txt: ["espeak", "-v", "ru", "-s", str(max(150, min(240, self.rate))), txt]
        return None

    def _kill_active_proc(self) -> None:
        with self._active_proc_lock:
            proc = self._active_proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            self._active_proc = None

    def _speak_with_unix_cmd(self, cmd_builder, text: str) -> None:
        proc = subprocess.Popen(
            cmd_builder(text),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with self._active_proc_lock:
            self._active_proc = proc
        try:
            while proc.poll() is None:
                if self._cancel_event.is_set():
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                    break
                time.sleep(0.02)
        finally:
            with self._active_proc_lock:
                if self._active_proc is proc:
                    self._active_proc = None

    def _speak_with_win_sapi(self, voice, text: str) -> None:
        voice.Speak(text, self.SVS_FLAGS_ASYNC | self.SVS_FLAG_PURGE_BEFORE_SPEAK)
        while True:
            done = voice.WaitUntilDone(25)
            if done:
                break
            if self._cancel_event.is_set():
                voice.Speak("", self.SVS_FLAGS_ASYNC | self.SVS_FLAG_PURGE_BEFORE_SPEAK)
                break

    def _speak_with_pyttsx3(self, engine_holder: list, text: str) -> None:
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pass
        import pyttsx3
        if not engine_holder:
            eng = pyttsx3.init()
            eng.setProperty("rate", self.rate)
            engine_holder.append(eng)
        eng = engine_holder[0]
        eng.say(text)
        eng.runAndWait()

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
        unix_cmd = None if sys.platform == "win32" else self._detect_unix_cmd()
        pyttsx_holder: list = []

        if sys.platform == "win32":
            if sapi_voice is not None:
                print("[TTS] Инициализирован прямой движок Windows SAPI5 SpVoice.")
            else:
                ps_proc = self._start_ps_fallback()
                if ps_proc is not None:
                    print("[TTS] Инициализирован движок Windows System.Speech.")

        while True:
            item = self._queue.get()
            if item is None:
                break
            if item is self._STOP_SENTINEL:
                self._cancel_event.clear()
                self._speaking_active.clear()
                self._speaking_until = 0.0
                self._kill_active_proc()
                if sapi_voice is not None:
                    try:
                        sapi_voice.Speak("", self.SVS_FLAGS_ASYNC | self.SVS_FLAG_PURGE_BEFORE_SPEAK)
                    except Exception:
                        pass
                continue

            text, start_meta = item
            if self._cancel_event.is_set():
                if start_meta is not None:
                    start_meta["ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    start_meta["event"].set()
                continue

            self._speaking_active.set()
            actual_start_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            if start_meta is not None:
                start_meta["ts"] = actual_start_ts
                start_meta["event"].set()

            try:
                if sapi_voice is not None:
                    self._speak_with_win_sapi(sapi_voice, text)
                elif ps_proc is not None and ps_proc.poll() is None and ps_proc.stdin is not None:
                    safe_line = " ".join(str(text).splitlines()).strip()
                    ps_proc.stdin.write(safe_line + "\n")
                    ps_proc.stdin.flush()
                elif unix_cmd is not None:
                    self._speak_with_unix_cmd(unix_cmd, text)
                else:
                    self._speak_with_pyttsx3(pyttsx_holder, text)
            except Exception as exc:
                print(f"[TTS] Ошибка озвучки '{text}': {exc}. Переключаюсь на резервный движок...")
                pyttsx_holder.clear()
                sapi_voice = self._create_win_sapi_voice() if sys.platform == "win32" else None
                try:
                    if sapi_voice is not None:
                        self._speak_with_win_sapi(sapi_voice, text)
                    elif unix_cmd is not None:
                        self._speak_with_unix_cmd(unix_cmd, text)
                    else:
                        self._speak_with_pyttsx3(pyttsx_holder, text)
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
        self._kill_active_proc()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(self._STOP_SENTINEL)

    def speak(self, text: str, allow_audio: bool = True, interrupt: bool = True) -> str:
        """
        Ставит фразу в озвучку и возвращает точный real_ts начала произнесения.
        interrupt=True — немедленно прерывает текущую речь (для ответов водителю < 1 с).
        interrupt=False — ждёт/озвучивает без принудительного обрыва предыдущей фразы.
        """
        clean = " ".join(str(text or "").split())
        fallback_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        if not clean or not allow_audio:
            return fallback_ts

        if interrupt:
            self._cancel_event.set()
            self._kill_active_proc()
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._queue.put(self._STOP_SENTINEL)
            self._cancel_event.clear()

        start_meta = {"ts": fallback_ts, "event": threading.Event()}
        self._speaking_until = time.monotonic() + self.SPEAKING_TAIL_SEC
        self._queue.put((clean, start_meta))
        start_meta["event"].wait(timeout=0.12)
        return start_meta["ts"]
