from dataclasses import dataclass, field
from typing import Dict, Optional, Set, Tuple
import pandas as pd


@dataclass
class DriverState:
    min_price: int = 0
    max_pickup_km: float = 30.0
    excluded_zones: Set[str] = field(default_factory=set)
    passenger_in_cabin: bool = False
    earnings: int = 0
    rides_count: int = 0
    announced_orders: Set[int] = field(default_factory=set)


@dataclass
class OrderDecision:
    order_id: int
    should_speak: bool          # Озвучивать ли заказ водителю
    action: str                 # "recommend", "announce" или "ignore"
    recommended_bid: int        # Рекомендуемая ставка, руб
    speech_text: str            # Готовая короткая фраза (6-9 слов, строго < 12)
    reason: str                 # Причина для UI-панели скрытых заказов
    score_hourly: float         # Ожидаемый доход в час с учётом простоя, руб/ч


class DecisionEngine:
    # Откалиброванные по датасету коэффициенты перевода прямой подачи в дорожную
    ROAD_FACTOR = 1.57
    PICKUP_SPEED_MPS = 4.2

    def __init__(self, zone_demand_df: pd.DataFrame):
        self.state = DriverState()
        zd = zone_demand_df.copy()
        zd["zone"] = zd["zone"].astype(str)
        zd["slot_start"] = pd.to_datetime(zd["slot_start"])
        zd["demand_ratio"] = zd["orders"] / zd["drivers_in_feed"].clip(lower=1)

        self.demand_lookup: Dict[Tuple[str, pd.Timestamp], float] = {
            (row.zone, row.slot_start): float(row.demand_ratio)
            for row in zd.itertuples()
        }
        self.zone_avg_demand: Dict[str, float] = zd.groupby("zone")["demand_ratio"].median().to_dict()

    def _get_past_demand(self, zone: str, current_ts: pd.Timestamp) -> float:
        """Спрос строго за последний завершённый 15-мин слот (без заглядывания в будущее)."""
        prev_slot = current_ts.floor("15min") - pd.Timedelta(minutes=15)
        return self.demand_lookup.get((str(zone), prev_slot), self.zone_avg_demand.get(str(zone), 1.0))

    def _estimate_idle_seconds(self, to_zone: str, current_ts: pd.Timestamp) -> float:
        """Оценка простоя после высадки по кривой спроса из отчёта (198 с .. 357 с)."""
        if str(to_zone) == "other":
            return 420.0
        demand = self._get_past_demand(to_zone, current_ts)
        if demand >= 1.5:
            return 198.0
        if demand >= 1.0:
            return 281.0
        if demand >= 0.7:
            return 305.0
        return 357.0

    def evaluate_order(
        self,
        order: dict,
        straight_pickup_m: float,
        current_ts: pd.Timestamp,
        source: str = "feed",       # "feed" или "smartnotif"
        is_expired: bool = False,
    ) -> OrderDecision:
        oid = int(order["order_id"])
        pax_price = int(order["passenger_price"])
        rec_price = int(order["recommended_price"])
        trip_dist_m = float(order["trip_distance_m"])
        trip_dur_s = float(order["trip_duration_s"])
        to_zone = str(order["to_zone"])

        # 1. Защита от просроченных и повторных заказов (-2 балла за озвучку истёкшего)
        if is_expired or oid in self.state.announced_orders:
            return OrderDecision(oid, False, "ignore", pax_price, "", "Заказ истёк или уже озвучен", 0.0)

        # 2. Пересчёт прямой подачи в дорожную дистанцию и время
        road_pickup_m = straight_pickup_m * self.ROAD_FACTOR
        pickup_km = round(road_pickup_m / 1000.0, 1)
        pickup_s = road_pickup_m / self.PICKUP_SPEED_MPS

        # 3. Голосовые фильтры водителя
        if pax_price < self.state.min_price:
            return OrderDecision(oid, False, "ignore", pax_price, "", f"Цена {pax_price} ₽ ниже фильтра {self.state.min_price} ₽", 0.0)
        if pickup_km > self.state.max_pickup_km:
            return OrderDecision(oid, False, "ignore", pax_price, "", f"Подача {pickup_km} км дальше фильтра {self.state.max_pickup_km} км", 0.0)
        if to_zone in self.state.excluded_zones or ("область" in self.state.excluded_zones and to_zone == "other"):
            return OrderDecision(oid, False, "ignore", pax_price, "", f"Зона {to_zone} в стоп-листе", 0.0)

        # 4. Экономика заказа
        idle_s = self._estimate_idle_seconds(to_zone, current_ts)
        cycle_hourly = pax_price / ((pickup_s + trip_dur_s + idle_s) / 3600.0)
        order_hourly = pax_price / ((pickup_s + trip_dur_s) / 3600.0)
        pax_vs_rec = pax_price / max(rec_price, 1)
        pickup_share = road_pickup_m / max(road_pickup_m + trip_dist_m, 1.0)

        # 5. Расчёт оптимальной ставки по кривой win_rate (60.3% при 1.00 vs 57.1% при 1.01-1.05)
        if pax_vs_rec >= 0.98:
            bid = pax_price
        elif pax_vs_rec >= 0.85:
            bid = min(rec_price, int(round(pax_price * 1.05 / 10.0) * 10))
        else:
            bid = rec_price

        # 6. Откалиброванное правило выгодности (баланс Recall / Precision под метрику жюри)
        if source == "smartnotif":
            # Для уведомлений критична быстрая подача (дерево Q4: ~266.5 м) и цена > 0.78 от рек.
            pickup_ok = (straight_pickup_m <= 420.0) and (pickup_share <= 0.28)
        else:
            # Для ленты опираемся на долю холостого пробега и общее время подачи (<= 5 мин)
            pickup_ok = (pickup_share <= 0.25) and (pickup_s <= 300.0)

        is_profitable = (
            pax_vs_rec >= 0.78
            and cycle_hourly >= 765.0
            and order_hourly >= 1060.0
            and pickup_ok
            and to_zone != "other"
        )

        if not is_profitable:
            return OrderDecision(
                oid, False, "ignore", bid, "",
                f"Ниже порога ({cycle_hourly:.0f} ₽/ч с простоем, pax/rec={pax_vs_rec:.2f})", cycle_hourly
            )

        # 7. Тихий режим при пассажире в салоне
        if self.state.passenger_in_cabin:
            return OrderDecision(oid, False, "ignore", bid, "", "Пассажир в салоне (тихий режим)", cycle_hourly)

        self.state.announced_orders.add(oid)

        # Короткая фраза (6-8 слов — строго меньше лимита в 12 слов)
        if bid == pax_price:
            phrase = f"Зона {to_zone}, подача {pickup_km} км, {pax_price} рублей, бери"
        else:
            phrase = f"Зона {to_zone}, подача {pickup_km} км, {pax_price}, ставь {bid}"

        return OrderDecision(oid, True, "recommend", bid, phrase, "Выгодный заказ", cycle_hourly)