"""
commands.py - разбор голосовых команд водителя (компонент 2).

Вход: строка от ASR ("ставь четыреста пятьдесят", "не дальше трёх километров").
Выход: Command(intent, ...). Без LLM, только правила: работает за доли миллисекунды.

Принцип: НИКОГДА не переспрашиваем. Если фраза не распознана, intent=UNKNOWN,
вызывающий код молчит (переспрос = 0 баллов за команду, а лишняя речь мешает).
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple


class Intent(str, Enum):
    ACCEPT = "accept"              # бери (по рекомендованной ставке)
    SKIP = "skip"                  # пропусти
    BID = "bid"                    # ставь 400 / накинь 50
    SET_FILTERS = "set_filters"    # только от 300, не дальше 3 км, в область не беру
    RESET_FILTERS = "reset_filters"  # покажи все, сбрось фильтры
    SHOW_SKIPPED = "show_skipped"  # что пропускаешь?
    EARNINGS = "earnings"          # сколько я заработал?
    REPEAT = "repeat"              # повтори
    WHERE = "where"                # где больше заказов?
    BREAK = "break"                # перерыв / устал
    QUIET_ON = "quiet_on"          # тише / пассажир в машине
    QUIET_OFF = "quiet_off"        # говори
    UNKNOWN = "unknown"


@dataclass
class Command:
    intent: Intent
    text: str = ""                              # исходная фраза
    price: Optional[int] = None                 # BID: абсолютная ставка, руб
    delta: Optional[int] = None                 # BID: прибавка/уменьшение к текущей ставке
    min_price: Optional[int] = None             # SET_FILTERS
    max_pickup_km: Optional[float] = None       # SET_FILTERS
    exclude_outside_city: Optional[bool] = None  # SET_FILTERS

    def __bool__(self) -> bool:
        return self.intent != Intent.UNKNOWN


# ---------------------------------------------------------------------------
# Числа словами (включая родительный падеж: "от трёхсот", "не дальше трёх")
# ---------------------------------------------------------------------------
_UNITS = {
    "ноль": 0, "нуль": 0,
    "один": 1, "одна": 1, "одно": 1, "одну": 1, "одного": 1,
    "два": 2, "две": 2, "двух": 2,
    "три": 3, "трех": 3,
    "четыре": 4, "четырех": 4,
    "пять": 5, "пяти": 5,
    "шесть": 6, "шести": 6,
    "семь": 7, "семи": 7,
    "восемь": 8, "восьми": 8,
    "девять": 9, "девяти": 9,
    "десять": 10, "десяти": 10,
    "одиннадцать": 11, "одиннадцати": 11,
    "двенадцать": 12, "двенадцати": 12,
    "тринадцать": 13, "тринадцати": 13,
    "четырнадцать": 14, "четырнадцати": 14,
    "пятнадцать": 15, "пятнадцати": 15,
    "шестнадцать": 16, "шестнадцати": 16,
    "семнадцать": 17, "семнадцати": 17,
    "восемнадцать": 18, "восемнадцати": 18,
    "девятнадцать": 19, "девятнадцати": 19,
}
_TENS = {
    "двадцать": 20, "двадцати": 20,
    "тридцать": 30, "тридцати": 30,
    "сорок": 40, "сорока": 40,
    "пятьдесят": 50, "пятидесяти": 50,
    "шестьдесят": 60, "шестидесяти": 60,
    "семьдесят": 70, "семидесяти": 70,
    "восемьдесят": 80, "восьмидесяти": 80,
    "девяносто": 90, "девяноста": 90,
}
_HUNDREDS = {
    "сто": 100, "ста": 100,
    "двести": 200, "двухсот": 200,
    "триста": 300, "трехсот": 300,
    "четыреста": 400, "четырехсот": 400,
    "пятьсот": 500, "пятисот": 500,
    "шестьсот": 600, "шестисот": 600,
    "семьсот": 700, "семисот": 700,
    "восемьсот": 800, "восьмисот": 800,
    "девятьсот": 900, "девятисот": 900,
}
_THOUSANDS = {"тысяча", "тысячу", "тысячи", "тысяч", "тыща", "тыщу", "тыщи", "тыщ"}
_HALF = {"полтора": 1.5, "полторы": 1.5}

_NUM_WORDS = set(_UNITS) | set(_TENS) | set(_HUNDREDS) | _THOUSANDS | set(_HALF)

_KM_UNITS = {"км", "километр", "километра", "километров", "километры", "километру"}
_M_UNITS = {"м", "метр", "метра", "метров", "метры", "метру"}
_RUB_UNITS = {"р", "руб", "рубль", "рубля", "рублей", "рубли"}

# контекст для чисел без единицы измерения
_DIST_CTX = {"дальше", "ближе", "подача", "подачу", "подачи", "пределах", "радиус", "радиусе"}
_PRICE_CTX = {"от", "минимум", "меньше", "ниже", "дешевле", "цена", "цене"}
# слова, по которым понимаем, что это установка фильтра
_FILTER_MARKERS = {
    "только", "дальше", "ближе", "минимум", "меньше", "ниже", "дешевле",
    "от", "до", "пределах", "максимум", "подача", "подачу", "подачи", "радиус",
}

# Команды, имеющие смысл только пока озвучен заказ. Вне окна (~15 с после озвучки)
# их нужно игнорировать: это главная защита от ложных срабатываний на шум и пассажира.
ORDER_INTENTS = {Intent.ACCEPT, Intent.SKIP, Intent.BID}


def needs_order_context(cmd: "Command") -> bool:
    return cmd.intent in ORDER_INTENTS


_BID_VERBS = {"ставь", "поставь", "ставлю", "ставка", "ставку", "предложи", "предлагай"}
_UP_VERBS = {"накинь", "добавь", "прибавь", "набавь", "повысь"}
_DOWN_VERBS = {"скинь", "убавь", "сбавь", "уменьши", "сними", "понизь"}
_UP_WORDS = {"больше", "выше", "дороже"}
_DOWN_WORDS = {"меньше", "ниже", "дешевле"}

# ---------------------------------------------------------------------------
# Токенизация
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[a-zа-я]+")


def normalize(text: str) -> str:
    s = text.lower().replace("ё", "е").replace("₽", " руб ")
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    s = re.sub(r"\bпол\s?километр\w*", "0.5 километра", s)
    return s


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(normalize(text))


def _is_digit(tok: str) -> bool:
    return bool(re.fullmatch(r"\d+(?:\.\d+)?", tok))


def _parse_number_at(tokens: List[str], i: int) -> Optional[Tuple[float, int]]:
    """Читает число, начиная с позиции i. Возвращает (значение, индекс следующего токена)."""
    n = len(tokens)
    total, cur, j, got = 0.0, 0.0, i, False
    while j < n:
        t = tokens[j]
        if _is_digit(t):
            if got:
                break
            cur, got = float(t), True
        elif t in _HALF:
            if got:
                break
            cur, got = _HALF[t], True
        elif t in _THOUSANDS:
            total += (cur if got and cur else 1) * 1000
            cur, got = 0.0, True
        elif t in _HUNDREDS or t in _TENS or t in _UNITS:
            cur += _HUNDREDS.get(t) or _TENS.get(t) or _UNITS.get(t) or 0
            got = True
        else:
            break
        j += 1
    if not got:
        return None
    value = total + cur
    # "три с половиной"
    if j + 1 < n and tokens[j] == "с" and tokens[j + 1].startswith("половин"):
        value += 0.5
        j += 2
    return value, j


def _number_spans(tokens: List[str]):
    """Все числа в фразе: (значение, начало, конец)."""
    i = 0
    while i < len(tokens):
        r = _parse_number_at(tokens, i)
        if r:
            yield r[0], i, r[1]
            i = r[1]
        else:
            i += 1


def _unit_after(tokens: List[str], j: int) -> str:
    nxt = tokens[j] if j < len(tokens) else ""
    if nxt in _KM_UNITS:
        return "km"
    if nxt in _M_UNITS:
        return "m"
    if nxt in _RUB_UNITS:
        return "rub"
    return ""


def _find_price(tokens: List[str]) -> Optional[int]:
    for val, i, j in _number_spans(tokens):
        if _unit_after(tokens, j) in ("km", "m"):
            continue
        if 30 <= val <= 100000:
            return int(round(val))
    return None


def _extract_filters(tokens: List[str]) -> Tuple[Optional[int], Optional[float]]:
    min_price: Optional[int] = None
    max_km: Optional[float] = None
    for val, i, j in _number_spans(tokens):
        unit = _unit_after(tokens, j)
        prev = set(tokens[max(0, i - 3):i])
        if unit == "km":
            max_km = float(val)
        elif unit == "m":
            max_km = val / 1000.0
        elif unit == "rub":
            min_price = int(round(val))
        elif prev & _DIST_CTX:
            max_km = float(val) if val <= 30 else val / 1000.0
        elif prev & _PRICE_CTX:
            min_price = int(round(val))
        elif "до" in prev:
            if val <= 30:
                max_km = float(val)
            else:
                min_price = int(round(val))
        else:  # эвристика по величине
            if val <= 30:
                max_km = float(val)
            elif val >= 50:
                min_price = int(round(val))
    if max_km is not None:
        max_km = round(max_km, 2)
    return min_price, max_km


# ---------------------------------------------------------------------------
# Регулярки намерений (работают по строке из нормализованных токенов)
# ---------------------------------------------------------------------------
_RE_EARNINGS = re.compile(r"сколько.*(заработ|денег|выручк|набрал|наездил)|(мой|общий) заработок|выручка")
_RE_SHOW_SKIPPED = re.compile(r"что (ты |я )?(пропуска|скрыва|скрыт|отсева|фильтру|не показыва)|скрыт|что пропущено")
_RE_RESET = re.compile(
    r"сброс|сними (все )?(фильтр|ограничен)|убери (все )?(фильтр|ограничен)|отмени (все )?(фильтр|ограничен)"
    r"|покажи все|показывай все|все заказы|без фильтров|фильтры (убери|отмен|сбрось)"
)
_RE_REPEAT = re.compile(r"повтори|еще раз|что за заказ|какой заказ|не расслышал|повторить")
_RE_WHERE = re.compile(r"где (сейчас )?(больше|много|заказ|встать)|куда (ехать|поехать|сместиться|встать)")
_RE_BREAK = re.compile(r"перерыв|отдохн|устал|пообедать|заправ|кофе")
_RE_QUIET_OFF_PASS = re.compile(r"пассажир (вышел|ушел|высадил)")
_RE_QUIET_ON = re.compile(r"тише|помолчи|молчи|режим тишины|тихий режим|не говори|без голоса|пассажир")
_RE_QUIET_OFF = re.compile(r"говори|можно говорить|громче|включи голос")

_RE_REGION = re.compile(r"област|пригород|загород|за город|межгород|в деревн")
_RE_NEG = re.compile(r"не бер|не надо|не нужн|без|не хочу|исключ|не показывай|не вози|не еду|не поеду")
_RE_POS = re.compile(r"бери|можно|показывай|разрешаю|берешь|берем")

_RE_SKIP = re.compile(
    r"\b(пропусти|пропускай|пропуск|отклони|отклоняй|откажись|отказ|следующий|мимо|скип)\b"
    r"|не (надо|нужно|бери|беру|хочу|буду|берем|берись)"
)
_RE_ACCEPT = re.compile(
    r"\b(бери|берем|возьми|возьмем|беру|принимай|принять|прими|принимаю|согласен|подтверждаю"
    r"|давай|поехали|погнали|ставь|поставь|ставлю)\b|по цене|по рекомендации"
)


def _parse_tokens(tokens: List[str], raw: str) -> Command:
    if not tokens:
        return Command(Intent.UNKNOWN, raw)
    s = " ".join(tokens)
    has = lambda *w: any(x in tokens for x in w)  # noqa: E731

    # --- служебные намерения -------------------------------------------------
    if _RE_EARNINGS.search(s):
        return Command(Intent.EARNINGS, raw)
    if _RE_SHOW_SKIPPED.search(s):
        return Command(Intent.SHOW_SKIPPED, raw)
    if _RE_RESET.search(s):
        return Command(Intent.RESET_FILTERS, raw)
    if _RE_REPEAT.search(s):
        return Command(Intent.REPEAT, raw)
    if _RE_WHERE.search(s):
        return Command(Intent.WHERE, raw)
    if _RE_BREAK.search(s):
        return Command(Intent.BREAK, raw)
    if _RE_QUIET_OFF_PASS.search(s):
        return Command(Intent.QUIET_OFF, raw)
    if _RE_QUIET_ON.search(s):
        return Command(Intent.QUIET_ON, raw)
    if _RE_QUIET_OFF.search(s):
        return Command(Intent.QUIET_OFF, raw)

    # --- относительная ставка: "накинь 50", "ставь на 50 меньше" -------------
    for val, i, j in _number_spans(tokens):
        if _unit_after(tokens, j) in ("km", "m"):
            continue
        after = tokens[j] if j < len(tokens) else ""
        before = tokens[i - 1] if i > 0 else ""
        v = int(round(val))
        if has(*_UP_VERBS):
            return Command(Intent.BID, raw, delta=v)
        if has(*_DOWN_VERBS):
            return Command(Intent.BID, raw, delta=-v)
        if before == "на" and after in _UP_WORDS:
            return Command(Intent.BID, raw, delta=v)
        if before == "на" and after in _DOWN_WORDS:
            return Command(Intent.BID, raw, delta=-v)
        break

    # --- ставка с глаголом: "ставь 400" --------------------------------------
    if has(*_BID_VERBS):
        price = _find_price(tokens)
        if price is not None:
            return Command(Intent.BID, raw, price=price)
        return Command(Intent.ACCEPT, raw)  # "ставь" без числа = бери по рекомендации

    # --- фильтры -------------------------------------------------------------
    min_price: Optional[int] = None
    max_km: Optional[float] = None
    exclude: Optional[bool] = None
    if _RE_REGION.search(s):
        if _RE_NEG.search(s):
            exclude = True
        elif _RE_POS.search(s):
            exclude = False
    if has(*_FILTER_MARKERS):
        min_price, max_km = _extract_filters(tokens)
    if min_price is not None or max_km is not None or exclude is not None:
        return Command(Intent.SET_FILTERS, raw, min_price=min_price,
                       max_pickup_km=max_km, exclude_outside_city=exclude)

    # --- пропустить ----------------------------------------------------------
    if _RE_SKIP.search(s) or ("дальше" in tokens and "не" not in tokens):
        return Command(Intent.SKIP, raw)

    # --- ставка без глагола: "за 400", "по 400", "четыреста" -----------------
    price = _find_price(tokens)
    if price is not None:
        return Command(Intent.BID, raw, price=price)

    # --- принять -------------------------------------------------------------
    if _RE_ACCEPT.search(s):
        return Command(Intent.ACCEPT, raw)

    return Command(Intent.UNKNOWN, raw)


# ---------------------------------------------------------------------------
# Словарь для ASR и нечёткая коррекция
# ---------------------------------------------------------------------------
_KEYWORDS = """
бери берем возьми возьмем беру принимай прими согласен давай поехали погнали
ставь поставь ставлю ставка предложи по цене рекомендации за
пропусти пропускай отклони откажись следующий мимо не надо нужно хочу буду дальше ближе
только от до минимум максимум меньше ниже дешевле больше выше дороже
рублей рубля рубль руб километр километра километров км метр метра метров
сколько я заработал заработок денег сегодня смену выручка
в область области пригород загород город межгород без
повтори еще раз что заказ какой скрыто пропускаешь скрываешь показывай покажи все
сбрось фильтры фильтр сними убери ограничения
тише помолчи молчи говори громче пассажир вышел где заказов куда ехать перерыв устал
накинь добавь прибавь скинь убавь на и с половиной пол подача подачи пределах радиус ты
""".split()


def grammar_words() -> List[str]:
    """Список слов для ограничения словаря Vosk (резко повышает точность в шуме)."""
    words = set(_KEYWORDS) | _NUM_WORDS
    words.add("[unk]")
    return sorted(words)


_VOCAB = [w for w in grammar_words() if w != "[unk]"]


def _fuzzy_fix(tokens: List[str]) -> List[str]:
    fixed = []
    for t in tokens:
        if _is_digit(t) or t in _VOCAB or len(t) < 4:
            fixed.append(t)
            continue
        m = difflib.get_close_matches(t, _VOCAB, n=1, cutoff=0.8)
        fixed.append(m[0] if m else t)
    return fixed


def parse(text: str) -> Command:
    """Главная функция. Никогда не бросает исключений и никогда не требует переспрашивать."""
    try:
        tokens = tokenize(text)
        cmd = _parse_tokens(tokens, text)
        if cmd.intent == Intent.UNKNOWN and tokens:
            cmd = _parse_tokens(_fuzzy_fix(tokens), text)
        return cmd
    except Exception:  # на демо лучше промолчать, чем упасть
        return Command(Intent.UNKNOWN, text)


# ---------------------------------------------------------------------------
# Состояние водителя: фильтры, которые он сказал голосом
# ---------------------------------------------------------------------------
@dataclass
class DriverState:
    min_price: Optional[int] = None
    max_pickup_km: Optional[float] = None
    exclude_outside_city: bool = False
    quiet: bool = False

    def apply(self, cmd: Command) -> Optional[str]:
        """Применяет команду к состоянию. Возвращает короткую фразу-подтверждение (или None)."""
        if cmd.intent == Intent.SET_FILTERS:
            parts = []
            if cmd.min_price is not None:
                self.min_price = cmd.min_price
                parts.append(f"от {cmd.min_price} рублей")
            if cmd.max_pickup_km is not None:
                self.max_pickup_km = cmd.max_pickup_km
                km = f"{cmd.max_pickup_km:g}".replace(".", ",")
                parts.append(f"подача до {km} км")
            if cmd.exclude_outside_city is not None:
                self.exclude_outside_city = cmd.exclude_outside_city
                parts.append("область не беру" if cmd.exclude_outside_city else "область беру")
            return "Ок, " + ", ".join(parts)
        if cmd.intent == Intent.RESET_FILTERS:
            self.min_price = None
            self.max_pickup_km = None
            self.exclude_outside_city = False
            return "Фильтры сброшены"
        if cmd.intent == Intent.QUIET_ON:
            self.quiet = True
            return None  # в тихом режиме ничего не говорим
        if cmd.intent == Intent.QUIET_OFF:
            self.quiet = False
            return "Ок"
        return None

    def passes(self, price: float, pickup_m: float, outside_city: Optional[bool] = None) -> bool:
        """Подходит ли заказ под фильтры водителя."""
        if self.min_price is not None and price < self.min_price:
            return False
        if self.max_pickup_km is not None and pickup_m > self.max_pickup_km * 1000:
            return False
        if self.exclude_outside_city and outside_city:
            return False
        return True

    def describe(self) -> str:
        """Ответ на «что пропускаешь?»: что именно скрыто фильтрами."""
        parts = []
        if self.min_price is not None:
            parts.append(f"дешевле {self.min_price} рублей")
        if self.max_pickup_km is not None:
            parts.append(f"подача дальше {self.max_pickup_km:g} км".replace(".", ","))
        if self.exclude_outside_city:
            parts.append("область")
        return "Скрыто: " + ", ".join(parts) if parts else "Ничего не скрыто"
