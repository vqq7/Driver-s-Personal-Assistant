def format_pickup_for_tts(straight_pickup_m: float) -> str:
    """Форматирует экранную подачу без точек, чтобы TTS не читал 'ноль точка восемь'."""
    meters = int(round(straight_pickup_m / 50.0) * 50)
    if meters < 1000:
        return f"{max(meters, 50)} метров"

    km = round(straight_pickup_m / 1000.0, 1)
    if km.is_integer():
        km_int = int(km)
        if km_int % 10 == 1 and km_int % 100 != 11:
            unit = "километр"
        elif km_int % 10 in (2, 3, 4) and km_int % 100 not in (12, 13, 14):
            unit = "километра"
        else:
            unit = "километров"
        return f"{km_int} {unit}"

    km_str = f"{km:.1f}".replace(".", ",")
    return f"{km_str} километра"


def format_minutes_for_tts(minutes: int) -> str:
    """Форматирует длительность в минутах с правильным склонением."""
    m = max(1, int(round(minutes)))
    if m % 10 == 1 and m % 100 != 11:
        return f"{m} минута"
    if m % 10 in (2, 3, 4) and m % 100 not in (12, 13, 14):
        return f"{m} минуты"
    return f"{m} минут"


def format_minutes_acc_for_tts(minutes: int) -> str:
    """Форматирует длительность в винительном падеже ('1 минуту', '3 минуты', '15 минут')."""
    m = max(1, int(round(minutes)))
    if m % 10 == 1 and m % 100 != 11:
        return f"{m} минуту"
    if m % 10 in (2, 3, 4) and m % 100 not in (12, 13, 14):
        return f"{m} минуты"
    return f"{m} минут"
