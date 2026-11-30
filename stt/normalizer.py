import re


class RussianNumberNormalizer:
    """Переводит числительные (включая тысячи, миллионы и дробные) в цифры."""

    UNITS = {
        "ноль": 0, "нуль": 0,
        "один": 1, "одна": 1, "одну": 1, "одного": 1,
        "два": 2, "две": 2, "двух": 2,
        "три": 3, "трех": 3, "трёх": 3,
        "четыре": 4, "четырех": 4, "четырёх": 4,
        "пять": 5, "пяти": 5,
        "шесть": 6, "шести": 6,
        "семь": 7, "семи": 7,
        "восемь": 8, "восьми": 8,
        "девять": 9, "девяти": 9,
        "десять": 10, "десяти": 10,
        "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
        "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
        "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    }
    TENS = {
        "двадцать": 20, "двадцати": 20,
        "тридцать": 30, "тридцати": 30,
        "сорок": 40, "сорока": 40,
        "пятьдесят": 50, "пятидесяти": 50,
        "шестьдесят": 60, "шестидесяти": 60,
        "семьдесят": 70, "семидесяти": 70,
        "восемьдесят": 80, "восьмидесяти": 80,
        "девяносто": 90, "девяноста": 90,
    }
    HUNDREDS = {
        "сто": 100, "ста": 100,
        "двести": 200, "двухсот": 200,
        "триста": 300, "трехсот": 300, "трёхсот": 300,
        "четыреста": 400, "четырехсот": 400, "четырёхсот": 400,
        "пятьсот": 500, "пятисот": 500,
        "шестьсот": 600, "шестисот": 600,
        "семьсот": 700, "семисот": 700,
        "восемьсот": 800, "восьмисот": 800,
        "девятьсот": 900, "девятисот": 900,
    }
    MULTIPLIERS = {
        "тысяча": 1_000, "тысячи": 1_000, "тысяч": 1_000, "тыщ": 1_000,
        "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000, "лям": 1_000_000,
    }

    @classmethod
    def normalize(cls, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"\bполкилометр\w*\b", "0.5 км", text)
        text = re.sub(r"\bполтор[аы]\b", "1.5", text)

        tokens = re.findall(r"\d+\.\d+|\w+|[^\w\s]", text, re.UNICODE)
        result = []
        total_val = 0
        current_chunk = 0
        has_number = False

        for token in tokens:
            if token in cls.MULTIPLIERS:
                mult = cls.MULTIPLIERS[token]
                total_val += (current_chunk if current_chunk > 0 else 1) * mult
                current_chunk = 0
                has_number = True
            elif token in cls.HUNDREDS:
                current_chunk += cls.HUNDREDS[token]
                has_number = True
            elif token in cls.TENS:
                current_chunk += cls.TENS[token]
                has_number = True
            elif token in cls.UNITS:
                current_chunk += cls.UNITS[token]
                has_number = True
            else:
                if has_number:
                    result.append(str(total_val + current_chunk))
                    total_val = 0
                    current_chunk = 0
                    has_number = False
                result.append(token)

        if has_number:
            result.append(str(total_val + current_chunk))

        normalized = " ".join(result)
        normalized = re.sub(
            r"\b(\d+)\s+с\s+половиной\b",
            lambda m: f"{int(m.group(1)) + 0.5}",
            normalized,
        )
        return normalized
