import re
from difflib import SequenceMatcher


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
        # Схлопываем двойные согласные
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

        # 2. Фонетическая схожесть
        pq = cls.phonetic_key(q)
        pc = cls.phonetic_key(c)
        phonetic_ratio = SequenceMatcher(None, pq, pc).ratio()

        # Взвешенное среднее: 60% точное написание + 40% звучание
        score = (0.6 * direct_ratio + 0.4 * phonetic_ratio) * 100.0

        # Штраф за несовпадение отрицаний и команд включения/выключения
        q_has_neg = bool(re.search(r"\b(?:не|ни|без)\b", q))
        c_has_neg = bool(re.search(r"\b(?:не|ни|без)\b", c))
        if q_has_neg != c_has_neg:
            score *= 0.55

        q_on = bool(re.search(r"\bвключ\w*", q))
        c_on = bool(re.search(r"\bвключ\w*", c))
        q_off = bool(re.search(r"\b(?:выключ|отключ)\w*", q))
        c_off = bool(re.search(r"\b(?:выключ|отключ)\w*", c))
        if (q_on and c_off) or (q_off and c_on):
            score *= 0.60

        return round(score, 1)
