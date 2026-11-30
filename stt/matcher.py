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
        # Схлопываем двойные согласные ("пассажыр" -> "пасажыр")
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

        # 2. Фонетическая схожесть (прощает ошибки в безударных гласных и звонких/глухих)
        pq = cls.phonetic_key(q)
        pc = cls.phonetic_key(c)
        phonetic_ratio = SequenceMatcher(None, pq, pc).ratio()

        # Взвешенное среднее: 60% точное написание + 40% звучание
        score = (0.6 * direct_ratio + 0.4 * phonetic_ratio) * 100.0

        # Защита от путаницы противоположных команд ("беру" vs "не беру")
        q_has_neg = bool(re.search(r"\b(?:не|ни|без)\b", q))
        c_has_neg = bool(re.search(r"\b(?:не|ни|без)\b", c))
        if q_has_neg != c_has_neg:
            score *= 0.55

        return round(score, 1)
