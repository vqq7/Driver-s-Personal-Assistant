from asr import _YO_FIX, build_grammar
from commands import Intent, parse
from wake import WakeGate


def run(gate, text, now):
    g = gate.feed(text, now)
    return g.action, (parse(g.text).intent if g.action == "command" else None)


def test_gate():
    g = WakeGate()
    assert run(g, "бери", 0) == ("ignore", None)                       # без активатора - игнор
    assert run(g, "драйви бери", 10) == ("command", Intent.ACCEPT)     # одной фразой
    assert run(g, "пропусти", 12) == ("command", Intent.SKIP)          # follow-up окно
    assert run(g, "пропусти", 30) == ("ignore", None)                  # окно закрылось
    assert run(g, "драйви", 40) == ("armed", None)                     # два шага
    assert run(g, "ставь четыреста", 43) == ("command", Intent.BID)
    assert run(g, "драйв и бери", 100)[0] == "command"                 # ASR разбил слово
    assert run(g, "драйвы пропусти", 200) == ("command", Intent.SKIP)  # нечёткое совпадение
    assert run(g, "помощник не дальше трёх километров", 300)[1] == Intent.SET_FILTERS
    assert run(g, "привет как дела", 500) == ("ignore", None)


def test_grammar_yo():
    class Fake:  # словарь модели: только формы с «ё»
        words = {"берём", "возьмём", "ещё", "трёх", "трёхсот", "четырёх", "четырёхсот",
                 "бери", "драйви", "помощник", "сто"}
        def vosk_model_find_word(self, w):
            return 1 if w in self.words else -1
    gr = build_grammar(Fake(), ["драйви", "дрив"])
    for w in ("берём", "трёх", "трёхсот", "ещё"):
        assert w in gr, w
    for w in ("берем", "трех", "дрив", "драйв"):
        assert w not in gr, w


if __name__ == "__main__":
    test_gate(); test_grammar_yo(); print("wake OK")
