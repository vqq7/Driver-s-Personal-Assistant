"""
wake.py - слово-активатор. Команда принимается только после «Драйви» (или «Помощник»).

Два способа сказать:
  1) одной фразой:  «Драйви, бери» / «Драйви, ставь четыреста»
  2) в два шага:    «Драйви» (пауза, помощник даёт сигнал) -> «бери»

После команды ещё follow_up_s секунд можно говорить без активатора
(«Драйви, не дальше трёх километров» ... «и от трёхсот рублей»).

Русская модель не знает написания «Drivee», поэтому произносим «Драйви».
Русские варианты проверяются по словарю модели (см. asr.build_grammar);
«помощник» есть всегда как запасной.
"""
from __future__ import annotations

import difflib
import time
from dataclasses import dataclass
from typing import Iterable, Optional

from commands import tokenize

WAKE_WORDS = ["драйви", "драйв", "дрив", "драйвер", "помощник", "напарник"]


@dataclass
class GateResult:
    action: str          # "command" | "armed" | "ignore"
    text: str = ""       # текст команды без слова-активатора
    woke: bool = False   # в этой фразе было слово-активатор


class WakeGate:
    def __init__(
        self,
        wake_words: Optional[Iterable[str]] = None,
        window_s: float = 6.0,       # сколько ждём команду после одинокого «Драйви»
        follow_up_s: float = 4.0,    # окно без активатора после команды
        cutoff: float = 0.8,         # нечёткое совпадение (ASR искажает слово)
        enabled: bool = True,
    ):
        self.wake_words = list(wake_words or WAKE_WORDS)
        self.window_s = window_s
        self.follow_up_s = follow_up_s
        self.cutoff = cutoff
        self.enabled = enabled
        self._armed_until = 0.0
        self._follow_until = 0.0

    def reset(self) -> None:
        self._armed_until = self._follow_until = 0.0

    def _is_wake(self, tok: str) -> bool:
        if tok in self.wake_words:
            return True
        return len(tok) >= 4 and bool(difflib.get_close_matches(tok, self.wake_words, n=1, cutoff=self.cutoff))

    def feed(self, text: str, now: Optional[float] = None) -> GateResult:
        now = time.time() if now is None else now
        tokens = tokenize(text)
        if not self.enabled:
            return GateResult("command", " ".join(tokens))

        n = 0
        if tokens and self._is_wake(tokens[0]):
            n = 1
        elif len(tokens) > 1 and self._is_wake(tokens[0] + tokens[1]):  # «драйв и» -> «драйви»
            n = 2

        if n:
            rest = " ".join(tokens[n:])
            if not rest:
                self._armed_until = now + self.window_s
                return GateResult("armed", "", True)
            self._armed_until = 0.0
            self._follow_until = now + self.follow_up_s
            return GateResult("command", rest, True)

        if now < self._armed_until:
            self._armed_until = 0.0
            self._follow_until = now + self.follow_up_s
            return GateResult("command", " ".join(tokens))
        if now < self._follow_until:
            self._follow_until = now + self.follow_up_s
            return GateResult("command", " ".join(tokens))
        return GateResult("ignore")
