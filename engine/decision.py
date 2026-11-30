from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple
import numpy as np
import pandas as pd

from engine.config import (
    DEFAULT_HOURLY_THRESHOLDS,
    DEFAULT_MEAN_IDLE_BY_HOUR,
    MIN_BASE_HOURLY_RUB,
    PICKUP_SPEED_MPS,
    ROAD_FACTOR,
)
from engine.formatters import format_pickup_for_tts
from models import DriverState, OrderDecision


class DecisionEngine:
    def __init__(
        self,
        zone_demand_df: Optional[pd.DataFrame] = None,
        zone_distances_df: Optional[pd.DataFrame] = None,
        hourly_thresholds: Optional[Dict[int, float]] = None,
        outside_city_trip_km: float = 20.0,
        outside_city_zone_km: float = 15.0,
    ):
        self.state = DriverState()
        self.hourly_thresholds = hourly_thresholds or dict(DEFAULT_HOURLY_THRESHOLDS)
        self.outside_city_trip_m = outside_city_trip_km * 1000.0
        self.outside_city_zone_km = outside_city_zone_km

        # Скользящее окно последних оценок cycle_hourly, чтобы порог адаптировался к текущему потоку
        self.recent_scores: Deque[float] = deque(maxlen=40)
        self.score_cache: Dict[int, float] = {}
        self.last_announced_ts: Optional[pd.Timestamp] = None

        self.demand_lookup: Dict[Tuple[str, pd.Timestamp], float] = {}
        self.zone_avg_demand: Dict[str, float] = {}
        self.global_median_demand: float = 1.0

        if zone_demand_df is not None and len(zone_demand_df) > 0:
            zd = zone_demand_df.copy()
            zd["zone"] = zd["zone"].astype(str)
            zd["slot_start"] = pd.to_datetime(zd["slot_start"])
            zd["demand_ratio"] = zd["orders"] / zd["drivers_in_feed"].clip(lower=1)
            self.demand_lookup = dict(zip(zip(zd["zone"], zd["slot_start"]), zd["demand_ratio"].astype(float)))
            self.zone_avg_demand = zd.groupby("zone")["demand_ratio"].median().to_dict()
            self.global_median_demand = float(zd["demand_ratio"].median())

        self.zone_dist_lookup: Dict[Tuple[str, str], float] = {}
        if zone_distances_df is not None and len(zone_distances_df) > 0:
            for row in zone_distances_df.itertuples():
                za, zb, d = str(row.zone_a), str(row.zone_b), float(row.distance_km)
                self.zone_dist_lookup[(za, zb)] = d
                self.zone_dist_lookup[(zb, za)] = d

    def apply_command(self, cmd: Any) -> None:
        """Обновляет состояние и фильтры водителя по распознанной голосовой команде."""
        intent = getattr(cmd, "intent", "")
        val = getattr(cmd, "value", None)

        if intent == "SET_MIN_PRICE" and val is not None:
            self.state.min_price = int(val)
        elif intent == "SET_MAX_DIST" and val is not None:
            self.state.max_pickup_km = float(val)
        elif intent == "EXCLUDE_ZONE" and val is not None:
            if str(val).lower() in ("область", "загород", "outside"):
                self.state.exclude_outside_city = True
            else:
                self.state.excluded_zones.add(str(val))
        elif intent == "RESET_FILTERS":
            self.state.min_price = 0
            self.state.max_pickup_km = 30.0
            self.state.excluded_zones.clear()
            self.state.exclude_outside_city = False
        elif intent == "PASSENGER_IN":
            self.state.quiet = True
        elif intent == "PASSENGER_OUT":
            self.state.quiet = False

    def recommend_best_zone(self, current_zone: Optional[str] = None) -> Tuple[Optional[str], Optional[float]]:
        """Находит лучшую зону по спросу и расстояние до неё из zone_distances."""
        numeric_demand = {
            z: v for z, v in self.zone_avg_demand.items()
            if str(z).isdigit() and str(z) not in self.state.excluded_zones
        }
        if not numeric_demand:
            return None, None

        best_zone = max(numeric_demand, key=numeric_demand.get)
        dist_km = None
        if current_zone and str(current_zone) != str(best_zone):
            dist_km = self.zone_dist_lookup.get((str(current_zone), str(best_zone)))
        return str(best_zone), dist_km

    def _estimate_idle_seconds(self, to_zone: str, current_ts: pd.Timestamp) -> float:
        """Оценка среднего простоя после высадки по часу суток и (если есть) спросу в зоне."""
        hour = int(current_ts.hour)
        base_mean_idle = DEFAULT_MEAN_IDLE_BY_HOUR.get(hour, 432.0)

        if not self.demand_lookup:
            return base_mean_idle

        prev_slot = current_ts.floor("15min") - pd.Timedelta(minutes=15)
        demand = self.demand_lookup.get(
            (str(to_zone), prev_slot),
            self.zone_avg_demand.get(str(to_zone), self.global_median_demand),
        )
        if demand >= 1.5:
            factor = 198.0 / 283.0
        elif demand >= 1.0:
            factor = 1.0
        elif demand >= 0.7:
            factor = 305.0 / 283.0
        else:
            factor = 357.0 / 283.0

        return base_mean_idle * factor

    def _is_outside_city(self, from_zone: str, to_zone: str, trip_dist_m: float) -> bool:
        """Проверка поездки в область: по флагу other, длине маршрута > 20 км или расстоянию между зонами."""
        if str(to_zone) == "other":
            return True
        if trip_dist_m > self.outside_city_trip_m:
            return True
        zone_km = self.zone_dist_lookup.get((str(from_zone), str(to_zone)))
        if zone_km is not None and zone_km > self.outside_city_zone_km:
            return True
        return False

    def _effective_threshold(self, current_ts: pd.Timestamp) -> float:
        """Адаптивный порог доходности: учитывает час суток, распределение потока и паузы без предложений."""
        base_hour_thr = self.hourly_thresholds.get(int(current_ts.hour), 820.0)

        if len(self.recent_scores) >= 6:
            p65 = float(np.percentile(list(self.recent_scores), 65))
            effective = 0.5 * base_hour_thr + 0.5 * p65
        else:
            effective = base_hour_thr

        if self.last_announced_ts is not None:
            silence_sec = (current_ts - self.last_announced_ts).total_seconds()
            if silence_sec > 90:
                effective -= min(120.0, (silence_sec - 90.0) * 1.0)

        return max(MIN_BASE_HOURLY_RUB, effective)

    def evaluate_order(
        self,
        order: dict,
        straight_pickup_m: float,
        current_ts: pd.Timestamp,
        is_expired: bool = False,
        source: str = "feed",
    ) -> OrderDecision:
        """
        Оценивает заказ по фильтрам и доходности.
        Всегда вычисляет реальный score_hourly и рекомендованную ставку, чтобы экран и команда 'бери'
        могли выбрать самый выгодный заказ из всех текущих.
        """
        oid = int(order["order_id"])
        pax_price = int(order["passenger_price"])
        rec_price = int(order["recommended_price"])
        trip_dist_m = float(order["trip_distance_m"])
        trip_dur_s = float(order["trip_duration_s"])
        from_zone = str(order.get("from_zone", ""))
        to_zone = str(order["to_zone"])

        # 1. Защита от просроченных и уже закрытых водителем заказов
        if is_expired or oid in self.state.closed_orders:
            return OrderDecision(oid, False, False, "ignore", pax_price, "", "Заказ истёк или уже обработан", self.score_cache.get(oid, 0.0))

        # 2. Защита от выбросов
        if not (60.0 <= trip_dur_s <= 4 * 3600.0 and 100.0 <= trip_dist_m <= 100_000.0 and pax_price > 0 and rec_price > 0):
            return OrderDecision(oid, False, False, "ignore", pax_price, "", "Выброс по длительности или дистанции", 0.0)

        # 3. Расчёт времени подачи, cycle_hourly и оптимальной ставки (до проверки фильтров — для прозрачного ранжирования)
        road_pickup_m = straight_pickup_m * ROAD_FACTOR
        pickup_s = road_pickup_m / PICKUP_SPEED_MPS
        idle_s = self._estimate_idle_seconds(to_zone, current_ts)

        cycle_hourly = pax_price / ((pickup_s + trip_dur_s + idle_s) / 3600.0)
        pax_vs_rec = pax_price / max(rec_price, 1)

        if pax_vs_rec >= 0.98:
            bid = pax_price
        elif pax_vs_rec >= 0.85:
            bid = min(rec_price, int(round(pax_price * 1.05 / 10.0) * 10))
        else:
            bid = rec_price

        # 4. Голосовые фильтры водителя
        screen_pickup_km = straight_pickup_m / 1000.0
        if pax_price < self.state.min_price:
            return OrderDecision(oid, False, False, "ignore", bid, "", f"Цена {pax_price} ₽ ниже фильтра {self.state.min_price} ₽", cycle_hourly)
        if screen_pickup_km > self.state.max_pickup_km:
            return OrderDecision(
                oid, False, False, "ignore", bid, "",
                f"Подача {screen_pickup_km:.1f} км дальше фильтра {self.state.max_pickup_km:.1f} км", cycle_hourly
            )
        if to_zone in self.state.excluded_zones:
            return OrderDecision(oid, False, False, "ignore", bid, "", f"Зона {to_zone} в стоп-листе", cycle_hourly)
        if self.state.exclude_outside_city and self._is_outside_city(from_zone, to_zone, trip_dist_m):
            return OrderDecision(oid, False, False, "ignore", bid, "", "Поездка в область (фильтр водителя)", cycle_hourly)

        # 5. Адаптивный критерий выгодности
        self.recent_scores.append(cycle_hourly)
        hour_threshold = self._effective_threshold(current_ts)
        is_profitable = (pax_vs_rec >= 0.78) and (cycle_hourly >= hour_threshold)

        if not is_profitable:
            return OrderDecision(
                oid, False, False, "ignore", bid, "",
                f"Ниже порога ({cycle_hourly:.0f} < {hour_threshold:.0f} ₽/ч, pax/rec={pax_vs_rec:.2f})",
                cycle_hourly,
            )

        # 6. Если заказ уже озвучивался в предыдущем снимке или включён тихий режим — не повторяем вслух,
        # но оставляем is_profitable=True и актуальный cycle_hourly для команды 'бери'
        if oid in self.state.announced_orders:
            return OrderDecision(oid, False, True, "recommend", bid, "", "Уже озвучен ранее", cycle_hourly)

        if self.state.quiet:
            return OrderDecision(oid, False, True, "ignore", bid, "", "Пассажир в салоне (тихий режим)", cycle_hourly)

        # 7. Готовим короткую реплику (6-7 слов, строго < 12)
        pickup_phrase = format_pickup_for_tts(straight_pickup_m)
        if bid == pax_price:
            phrase = f"{pax_price} рублей, подача {pickup_phrase}, бери"
        else:
            phrase = f"{pax_price} рублей, подача {pickup_phrase}, ставь {bid}"

        return OrderDecision(oid, True, True, "recommend", bid, phrase, "Выгодный заказ", cycle_hourly)

    def mark_announced(self, oid: int, current_ts: pd.Timestamp) -> None:
        self.state.announced_orders.add(oid)
        self.last_announced_ts = current_ts
