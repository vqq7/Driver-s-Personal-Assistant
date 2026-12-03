from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple
import math
import numpy as np
import pandas as pd

from engine.config import (
    DEFAULT_HOURLY_THRESHOLDS,
    DEFAULT_MEAN_IDLE_BY_HOUR,
    DEFAULT_ZONE_DEMAND_PRIOR,
    MIN_BASE_HOURLY_RUB,
    PICKUP_SPEED_MPS,
    ROAD_FACTOR,
)
from engine.formatters import format_pickup_for_tts
from models import DriverState, OrderDecision


def _norm_zone(value: Any) -> str:
    """Нормализует идентификатор зоны: 12 / 12.0 / '12.0' / ' 12 ' -> '12', NaN/None -> ''."""
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return ""
        if float(value).is_integer():
            return str(int(value))
        return str(value)
    s = str(value).strip()
    if not s or s.lower() in ("nan", "none", "<na>"):
        return ""
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def _safe_float(value: Any) -> Optional[float]:
    """Преобразует значение в конечный float, возвращая None для пустых, NaN и inf."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


class DecisionEngine:
    # Гиперпараметры модели оценки и порога выгодности
    THRESHOLD_MULTIPLIER: float = 1.26
    MIN_PAX_VS_REC: float = 0.78
    SMARTNOTIF_BONUS_RUB: float = 20.0
    DEADHEAD_SPEED_MPS: float = 9.0
    DEADHEAD_FREE_KM: float = 6.0
    DEADHEAD_WEIGHT: float = 0.25
    DEADHEAD_MAX_SEC: float = 90.0

    # Пороги для качественных фильтров поездок без чисел
    SHORT_TRIP_MAX_KM: float = 5.0
    NO_SHORT_TRIP_MIN_KM: float = 3.0
    NO_LONG_TRIP_MAX_KM: float = 10.0
    LONG_TRIP_MIN_KM: float = 8.0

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

        # Скользящее окно последних 40 уникальных заказов (order_id -> cycle_hourly)
        self.recent_scores: "OrderedDict[int, float]" = OrderedDict()
        self.recent_scores_maxlen: int = 40
        self.score_cache: Dict[int, float] = {}
        self.session_start_ts: Optional[pd.Timestamp] = None
        self.last_announced_ts: Optional[pd.Timestamp] = None

        self.demand_lookup: Dict[Tuple[str, pd.Timestamp], float] = {}
        self.zone_avg_demand: Dict[str, float] = {}
        self.global_median_demand: float = 1.0
        self._demand_df: Optional[pd.DataFrame] = None
        self._max_demand_ts: Optional[pd.Timestamp] = None
        self._past_demand_cache_slot: Optional[pd.Timestamp] = None
        self._past_zone_avg: Dict[str, float] = {}
        self._past_global_med: float = 1.0

        if zone_demand_df is not None and len(zone_demand_df) > 0:
            zd = zone_demand_df.copy()
            zd["zone"] = zd["zone"].map(_norm_zone)
            zd = zd[zd["zone"] != ""]
            zd["slot_start"] = pd.to_datetime(zd["slot_start"], errors="coerce")
            zd["orders"] = pd.to_numeric(zd["orders"], errors="coerce")
            zd["drivers_in_feed"] = pd.to_numeric(zd["drivers_in_feed"], errors="coerce")
            zd = zd.dropna(subset=["slot_start", "orders", "drivers_in_feed"])
            if len(zd) > 0:
                zd["demand_ratio"] = (zd["orders"] / zd["drivers_in_feed"].clip(lower=1)).astype(float)
                self._demand_df = zd[["zone", "slot_start", "demand_ratio"]].sort_values("slot_start").reset_index(drop=True)
                self._max_demand_ts = pd.Timestamp(self._demand_df["slot_start"].max())
                self.demand_lookup = dict(zip(zip(zd["zone"], zd["slot_start"]), zd["demand_ratio"]))
                self.zone_avg_demand = zd.groupby("zone")["demand_ratio"].median().to_dict()
                self.global_median_demand = float(zd["demand_ratio"].median())

        self.zone_dist_lookup: Dict[Tuple[str, str], float] = {}
        if zone_distances_df is not None and len(zone_distances_df) > 0:
            for row in zone_distances_df.itertuples():
                za = _norm_zone(getattr(row, "zone_a", ""))
                zb = _norm_zone(getattr(row, "zone_b", ""))
                d = _safe_float(getattr(row, "distance_km", None))
                if za and zb and d is not None and d >= 0:
                    self.zone_dist_lookup[(za, zb)] = d
                    self.zone_dist_lookup[(zb, za)] = d

    def _get_past_demand_stats(self, current_ts: Optional[pd.Timestamp]) -> Tuple[Dict[str, float], float]:
        """
        Возвращает статистику спроса по слотам до current_ts.
        Если zone_demand.csv целиком исторический (max_ts < current_ts), работает за O(1).
        """
        if self._demand_df is None or len(self._demand_df) == 0:
            return {}, 1.0
        if current_ts is None:
            return self.zone_avg_demand, self.global_median_demand

        cur_slot = pd.Timestamp(current_ts).floor("15min")
        if self._max_demand_ts is not None and self._max_demand_ts < cur_slot:
            return self.zone_avg_demand, self.global_median_demand

        if self._past_demand_cache_slot != cur_slot:
            past = self._demand_df[self._demand_df["slot_start"] < cur_slot]
            if len(past) > 0:
                self._past_zone_avg = past.groupby("zone")["demand_ratio"].median().to_dict()
                self._past_global_med = float(past["demand_ratio"].median())
            else:
                self._past_zone_avg = {}
                self._past_global_med = 1.0
            self._past_demand_cache_slot = cur_slot

        return self._past_zone_avg, self._past_global_med

    def _record_unique_score(self, oid: int, score: float) -> None:
        if oid in self.recent_scores:
            self.recent_scores.move_to_end(oid)
        self.recent_scores[oid] = score
        while len(self.recent_scores) > self.recent_scores_maxlen:
            self.recent_scores.popitem(last=False)

    def _snapshot_filters(self) -> Dict[str, Any]:
        st = self.state
        return {
            "min_price": st.min_price,
            "max_pickup_km": st.max_pickup_km,
            "min_hourly": st.min_hourly,
            "min_trip_km": st.min_trip_km,
            "max_trip_km": st.max_trip_km,
            "min_trip_min": st.min_trip_min,
            "max_trip_min": st.max_trip_min,
            "target_zone": st.target_zone,
            "exclude_outside_city": st.exclude_outside_city,
            "excluded_zones": set(st.excluded_zones),
            "quiet": st.quiet,
        }

    def _push_filter_snapshot(self) -> None:
        self.state.filter_history.append(self._snapshot_filters())
        if len(self.state.filter_history) > 20:
            self.state.filter_history.pop(0)

    def undo_last_filter(self) -> bool:
        """Откатывает последнее применённое условие/фильтр водителя."""
        if not self.state.filter_history:
            return False
        snap = self.state.filter_history.pop()
        st = self.state
        st.min_price = int(snap["min_price"])
        st.max_pickup_km = float(snap["max_pickup_km"])
        st.min_hourly = int(snap["min_hourly"])
        st.min_trip_km = float(snap["min_trip_km"])
        st.max_trip_km = float(snap["max_trip_km"])
        st.min_trip_min = float(snap["min_trip_min"])
        st.max_trip_min = float(snap["max_trip_min"])
        st.target_zone = snap["target_zone"]
        st.exclude_outside_city = bool(snap["exclude_outside_city"])
        st.excluded_zones = set(snap["excluded_zones"])
        self.set_quiet(bool(snap["quiet"]))
        return True

    def set_quiet(self, enabled: bool) -> None:
        was_quiet = self.state.quiet
        self.state.quiet = bool(enabled)
        if was_quiet and not self.state.quiet:
            self.session_start_ts = None
            self.last_announced_ts = None

    def _set_quiet(self, enabled: bool) -> None:
        self.set_quiet(enabled)

    def _reset_all_filters(self) -> None:
        self.state.min_price = 0
        self.state.max_pickup_km = 30.0
        self.state.min_hourly = 0
        self.state.min_trip_km = 0.0
        self.state.max_trip_km = 0.0
        self.state.min_trip_min = 0.0
        self.state.max_trip_min = 0.0
        self.state.target_zone = None
        self.state.exclude_outside_city = False
        self.state.excluded_zones.clear()
        self.state.filter_history.clear()
        self.set_quiet(False)

    def _apply_filter_payload(self, payload: Any) -> None:
        if payload is None:
            return

        def get_field(name: str, default: Any = None) -> Any:
            if isinstance(payload, dict):
                return payload.get(name, default)
            return getattr(payload, name, default)

        self._push_filter_snapshot()

        if get_field("reset"):
            self._reset_all_filters()

        min_price = get_field("min_price")
        if min_price is not None:
            self.state.min_price = int(float(min_price))

        max_dist = get_field("max_pickup_km")
        if max_dist is None:
            max_dist = get_field("max_dist")
        if max_dist is None:
            max_dist_m = get_field("max_pickup_m")
            if max_dist_m is not None:
                max_dist = float(max_dist_m) / 1000.0
        if max_dist is not None:
            self.state.max_pickup_km = float(max_dist)

        min_hourly = get_field("min_hourly")
        if min_hourly is not None:
            self.state.min_hourly = int(float(min_hourly))

        min_trip_km = get_field("min_trip_km")
        if min_trip_km is not None:
            self.state.min_trip_km = float(min_trip_km)

        max_trip_km = get_field("max_trip_km")
        if max_trip_km is not None:
            self.state.max_trip_km = float(max_trip_km)

        min_trip_min = get_field("min_trip_min")
        if min_trip_min is not None:
            self.state.min_trip_min = float(min_trip_min)

        max_trip_min = get_field("max_trip_min")
        if max_trip_min is not None:
            self.state.max_trip_min = float(max_trip_min)

        target_zone = get_field("target_zone")
        if target_zone is not None:
            tz_norm = _norm_zone(target_zone)
            self.state.target_zone = tz_norm if tz_norm.isdigit() else None

        excl_out = get_field("exclude_outside_city")
        if excl_out is not None:
            self.state.exclude_outside_city = bool(excl_out)

        zones = get_field("excluded_zones")
        if zones is None:
            zones = get_field("exclude_zones")
        if zones is not None:
            if isinstance(zones, (str, int, float)):
                zones = [zones]
            for z in zones:
                z_norm = _norm_zone(z)
                if z_norm.isdigit():
                    self.state.excluded_zones.add(z_norm)

        unex = get_field("unexclude_zones")
        if unex is not None:
            if isinstance(unex, (str, int, float)):
                unex = [unex]
            for z in unex:
                z_norm = _norm_zone(z)
                if z_norm:
                    self.state.excluded_zones.discard(z_norm)

        quiet = get_field("quiet")
        if quiet is None:
            quiet = get_field("passenger_in_cabin")
        if quiet is not None:
            self._set_quiet(bool(quiet))

    def apply_command(self, cmd: Any) -> None:
        """Обновляет состояние и фильтры водителя по распознанной команде."""
        if isinstance(cmd, dict):
            intent = cmd.get("intent", "")
            val = cmd.get("value")
            payload = cmd.get("filters") or (val if isinstance(val, dict) else cmd)
        else:
            intent = getattr(cmd, "intent", "")
            val = getattr(cmd, "value", None)
            payload = getattr(cmd, "filters", None) or (val if isinstance(val, dict) else cmd)

        if intent == "SET_FILTERS":
            self._apply_filter_payload(payload)
        elif intent == "SET_MIN_PRICE" and val is not None:
            self._push_filter_snapshot()
            self.state.min_price = int(float(val))
        elif intent == "SET_MAX_DIST" and val is not None:
            self._push_filter_snapshot()
            self.state.max_pickup_km = float(val)
        elif intent == "SET_MIN_HOURLY" and val is not None:
            self._push_filter_snapshot()
            self.state.min_hourly = int(float(val))
        elif intent == "SET_MIN_TRIP_KM" and val is not None:
            self._push_filter_snapshot()
            self.state.min_trip_km = float(val)
        elif intent == "SET_MAX_TRIP_KM" and val is not None:
            self._push_filter_snapshot()
            self.state.max_trip_km = float(val)
        elif intent == "SET_MIN_TRIP_MIN" and val is not None:
            self._push_filter_snapshot()
            self.state.min_trip_min = float(val)
        elif intent == "SET_MAX_TRIP_MIN" and val is not None:
            self._push_filter_snapshot()
            self.state.max_trip_min = float(val)
        elif intent == "SHORT_TRIPS_ONLY":
            self._push_filter_snapshot()
            self.state.max_trip_km = self.SHORT_TRIP_MAX_KM
            self.state.min_trip_km = 0.0
        elif intent == "NO_SHORT_TRIPS":
            self._push_filter_snapshot()
            self.state.min_trip_km = self.NO_SHORT_TRIP_MIN_KM
        elif intent == "NO_LONG_TRIPS":
            self._push_filter_snapshot()
            self.state.max_trip_km = self.NO_LONG_TRIP_MAX_KM
        elif intent == "LONG_TRIPS_ONLY":
            self._push_filter_snapshot()
            self.state.min_trip_km = self.LONG_TRIP_MIN_KM
            self.state.max_trip_km = 0.0
        elif intent == "SET_TARGET_ZONE" and val is not None:
            tz_norm = _norm_zone(val)
            if tz_norm.isdigit():
                self._push_filter_snapshot()
                self.state.target_zone = tz_norm
        elif intent == "RESET_TARGET_ZONE":
            self._push_filter_snapshot()
            self.state.target_zone = None
        elif intent == "EXCLUDE_OUTSIDE_CITY":
            self._push_filter_snapshot()
            self.state.exclude_outside_city = True
        elif intent == "ALLOW_OUTSIDE_CITY":
            self._push_filter_snapshot()
            self.state.exclude_outside_city = False
        elif intent == "EXCLUDE_ZONE" and val is not None:
            z_norm = _norm_zone(val)
            if z_norm.isdigit():
                self._push_filter_snapshot()
                self.state.excluded_zones.add(z_norm)
        elif intent == "UNEXCLUDE_ZONE" and val is not None:
            z_norm = _norm_zone(val)
            if z_norm:
                self._push_filter_snapshot()
                self.state.excluded_zones.discard(z_norm)
        elif intent == "RESET_PRICE_FILTER":
            self._push_filter_snapshot()
            self.state.min_price = 0
        elif intent == "RESET_DIST_FILTER":
            self._push_filter_snapshot()
            self.state.max_pickup_km = 30.0
        elif intent == "RESET_HOURLY_FILTER":
            self._push_filter_snapshot()
            self.state.min_hourly = 0
        elif intent == "RESET_TRIP_FILTER":
            self._push_filter_snapshot()
            self.state.min_trip_km = 0.0
            self.state.max_trip_km = 0.0
            self.state.min_trip_min = 0.0
            self.state.max_trip_min = 0.0
        elif intent == "RESET_ZONES_FILTER":
            self._push_filter_snapshot()
            self.state.excluded_zones.clear()
        elif intent == "RESET_FILTERS":
            self._reset_all_filters()
        elif intent == "SET_GOAL" and val is not None:
            self.state.shift_goal = int(float(val))
            self.state.goal_reached_announced = self.state.earnings >= self.state.shift_goal
        elif intent == "RESET_GOAL":
            self.state.shift_goal = 0
            self.state.goal_reached_announced = False
        elif intent == "ADD_EXPENSE" and val is not None:
            self.state.expenses += int(float(val))
        elif intent in ("PASSENGER_IN", "TAKE_BREAK"):
            self._push_filter_snapshot()
            self._set_quiet(True)
        elif intent == "PASSENGER_OUT":
            self._set_quiet(False)

    def is_outside_city(self, from_zone: str, to_zone: str, trip_distance_m: float) -> bool:
        """Определяет поездку в область по длине маршрута (> 20 км), дистанции между зонами (> 15 км) или зоне other."""
        fz = _norm_zone(from_zone)
        tz = _norm_zone(to_zone)
        if tz == "other" or fz == "other":
            return True
        if trip_distance_m > self.outside_city_trip_m:
            return True
        if fz and tz and fz != tz:
            z_dist = self.zone_dist_lookup.get((fz, tz))
            if z_dist is not None and z_dist > self.outside_city_zone_km:
                return True
        return False

    def _get_recent_demand_map(self, current_ts: Optional[pd.Timestamp]) -> Dict[str, float]:
        """Возвращает спрос по зонам за последний завершённый 15-минутный слот (или последний час)."""
        if self._demand_df is not None and len(self._demand_df) > 0 and current_ts is not None:
            cur_slot = pd.Timestamp(current_ts).floor("15min")
            prev_slot = cur_slot - pd.Timedelta(minutes=15)
            recent = self._demand_df[self._demand_df["slot_start"] == prev_slot]
            if len(recent) >= 3:
                return recent.groupby("zone")["demand_ratio"].median().to_dict()
            hour_ago = cur_slot - pd.Timedelta(minutes=60)
            window = self._demand_df[(self._demand_df["slot_start"] >= hour_ago) & (self._demand_df["slot_start"] < cur_slot)]
            if len(window) >= 3:
                return window.groupby("zone")["demand_ratio"].median().to_dict()
        zone_stats, _ = self._get_past_demand_stats(current_ts)
        return zone_stats if zone_stats else dict(DEFAULT_ZONE_DEMAND_PRIOR)

    def recommend_best_zone(
        self,
        current_zone: Optional[str] = None,
        current_ts: Optional[pd.Timestamp] = None,
    ) -> Tuple[Optional[str], Optional[float]]:
        """Находит лучшую зону с учётом актуального спроса за последний слот и расстояния от водителя."""
        active_demand = self._get_recent_demand_map(current_ts)
        numeric_demand = {
            str(z): float(v) for z, v in active_demand.items()
            if str(z).isdigit() and str(z) not in self.state.excluded_zones
        }
        if not numeric_demand:
            numeric_demand = {
                z: v for z, v in DEFAULT_ZONE_DEMAND_PRIOR.items()
                if str(z).isdigit() and str(z) not in self.state.excluded_zones
            }
        if not numeric_demand:
            return None, None

        cur_norm = _norm_zone(current_zone)
        if not cur_norm or not self.zone_dist_lookup:
            best_zone = max(numeric_demand, key=numeric_demand.get)
            dist_km = self.zone_dist_lookup.get((cur_norm, best_zone)) if (cur_norm and cur_norm != best_zone) else None
            return str(best_zone), dist_km

        def _zone_score(z: str) -> float:
            dem = numeric_demand[z]
            if z == cur_norm:
                return dem
            d = self.zone_dist_lookup.get((cur_norm, z))
            if d is None:
                return dem * 0.6
            return dem / (1.0 + d / 5.0)

        best_zone = max(numeric_demand, key=_zone_score)
        dist_km = 0.0 if best_zone == cur_norm else self.zone_dist_lookup.get((cur_norm, best_zone))
        return str(best_zone), dist_km

    def get_zone_demand_level(self, zone: str, current_ts: Optional[pd.Timestamp] = None) -> Optional[float]:
        """Возвращает оценку спроса в зоне по прошедшим интервалам."""
        z_norm = _norm_zone(zone)
        if not z_norm:
            return None
        if current_ts is not None and self.demand_lookup:
            prev_slot = pd.Timestamp(current_ts).floor("15min") - pd.Timedelta(minutes=15)
            d = self.demand_lookup.get((z_norm, prev_slot))
            if d is not None and math.isfinite(d):
                return float(d)
        zone_stats, _ = self._get_past_demand_stats(current_ts)
        if z_norm in zone_stats:
            return float(zone_stats[z_norm])
        if z_norm in DEFAULT_ZONE_DEMAND_PRIOR:
            return float(DEFAULT_ZONE_DEMAND_PRIOR[z_norm])
        return None

    def _estimate_deadhead_seconds(self, to_zone: str, current_ts: pd.Timestamp) -> float:
        """Оценивает время холостого переезда из зоны с низким спросом до ближайшей горячей зоны."""
        if not self.zone_dist_lookup:
            return 0.0
        tz = _norm_zone(to_zone)
        if not tz or not tz.isdigit():
            return 0.0

        zone_stats, _ = self._get_past_demand_stats(current_ts)
        active_map = zone_stats if zone_stats else DEFAULT_ZONE_DEMAND_PRIOR
        tz_demand = active_map.get(tz, 0.0)
        if tz_demand >= 0.45:
            return 0.0

        hot_zones = [z for z, v in active_map.items() if str(z).isdigit() and v >= 0.7]
        if not hot_zones:
            return 0.0

        min_dist_km: Optional[float] = None
        for hz in hot_zones:
            d = self.zone_dist_lookup.get((tz, str(hz)))
            if d is not None and (min_dist_km is None or d < min_dist_km):
                min_dist_km = d

        if min_dist_km is None or min_dist_km <= self.DEADHEAD_FREE_KM:
            return 0.0

        extra_m = (min_dist_km - self.DEADHEAD_FREE_KM) * 1000.0
        return min(self.DEADHEAD_MAX_SEC, (extra_m / self.DEADHEAD_SPEED_MPS) * self.DEADHEAD_WEIGHT)

    @staticmethod
    def estimate_bid_win_prob(pax_price: int, rec_price: int, bid: int) -> float:
        """Оценивает вероятность принятия ставки пассажиром в зависимости от надбавки."""
        if bid <= pax_price:
            return 1.0
        markup_over_pax = (bid - pax_price) / max(pax_price, 1)
        ratio_vs_rec = bid / max(rec_price, 1)
        prob = 0.65 * math.exp(-3.2 * markup_over_pax)
        if ratio_vs_rec > 1.0:
            prob *= math.exp(-4.0 * (ratio_vs_rec - 1.0))
        return max(0.08, min(0.85, prob))

    def _estimate_idle_seconds(self, to_zone: str, current_ts: pd.Timestamp) -> float:
        ts = pd.Timestamp(current_ts)
        hour = int(ts.hour)
        base_mean_idle = DEFAULT_MEAN_IDLE_BY_HOUR.get(hour, 432.0)

        if not self.demand_lookup:
            return base_mean_idle

        z_norm = _norm_zone(to_zone)
        prev_slot = ts.floor("15min") - pd.Timedelta(minutes=15)
        demand = self.demand_lookup.get((z_norm, prev_slot))
        if demand is None:
            past_avg, past_med = self._get_past_demand_stats(ts)
            demand = past_avg.get(z_norm, past_med)
        if demand is None or not math.isfinite(demand):
            return base_mean_idle

        if demand >= 1.5:
            factor = 0.86
        elif demand >= 1.0:
            factor = 0.96
        elif demand >= 0.7:
            factor = 1.04
        else:
            factor = 1.15

        return base_mean_idle * factor

    def _effective_threshold(
        self,
        current_ts: pd.Timestamp,
        source: str = "feed",
        exclude_oid: Optional[int] = None,
    ) -> float:
        ts = pd.Timestamp(current_ts)
        base_hour_thr = self.hourly_thresholds.get(int(ts.hour), 830.0) * self.THRESHOLD_MULTIPLIER

        if exclude_oid is not None and exclude_oid in self.recent_scores:
            sample = [v for k, v in self.recent_scores.items() if k != exclude_oid]
        else:
            sample = list(self.recent_scores.values())

        if len(sample) >= 6:
            p65 = float(np.percentile(sample, 65))
            effective = 0.65 * base_hour_thr + 0.35 * p65
        else:
            effective = base_hour_thr

        if source == "smartnotif":
            effective -= self.SMARTNOTIF_BONUS_RUB

        ref_ts = self.last_announced_ts or self.session_start_ts
        if ref_ts is not None:
            silence_sec = (ts - ref_ts).total_seconds()
            if silence_sec > 120:
                effective -= min(40.0, (silence_sec - 120.0) * 0.5)

        return max(MIN_BASE_HOURLY_RUB * self.THRESHOLD_MULTIPLIER, effective)

    def evaluate_order(
        self,
        order: dict,
        straight_pickup_m: float,
        current_ts: pd.Timestamp,
        is_expired: bool = False,
        source: str = "feed",
        auto_mark_announced: bool = True,
    ) -> OrderDecision:
        try:
            oid_num = _safe_float(order.get("order_id"))
            if oid_num is None:
                return OrderDecision(-1, False, False, "ignore", 0, "", "Некорректный ID заказа", 0.0)
            oid = int(oid_num)

            ts = pd.Timestamp(current_ts)
            if self.session_start_ts is None:
                self.session_start_ts = ts

            pax_num = _safe_float(order.get("passenger_price"))
            if pax_num is None or pax_num <= 0:
                return OrderDecision(oid, False, False, "ignore", 0, "", "Некорректная цена", 0.0)
            pax_price = int(round(pax_num))

            rec_num = _safe_float(order.get("recommended_price"))
            rec_price = int(round(rec_num)) if (rec_num is not None and rec_num > 0) else pax_price

            trip_dist_m = _safe_float(order.get("trip_distance_m"))
            trip_dur_s = _safe_float(order.get("trip_duration_s"))
            pickup_m = _safe_float(straight_pickup_m)

            if trip_dist_m is None or trip_dur_s is None or pickup_m is None or pickup_m < 0:
                return OrderDecision(oid, False, False, "ignore", pax_price, "", "Некорректные координаты/дистанция", 0.0)

            from_zone = _norm_zone(order.get("from_zone", ""))
            to_zone = _norm_zone(order.get("to_zone", ""))

            if is_expired or oid in self.state.closed_orders:
                return OrderDecision(oid, False, False, "ignore", pax_price, "", "Заказ истёк или уже обработан", self.score_cache.get(oid, 0.0))

            if not (60.0 <= trip_dur_s <= 4 * 3600.0 and 100.0 <= trip_dist_m <= 100_000.0):
                return OrderDecision(oid, False, False, "ignore", pax_price, "", "Выброс по длительности или дистанции", 0.0)

            # Оптимальная ставка
            pax_vs_rec = pax_price / max(rec_price, 1)
            if pax_vs_rec >= 0.98:
                bid = pax_price
            elif pax_vs_rec >= 0.85:
                bid = max(pax_price, min(rec_price, int(round(pax_price * 1.05 / 10.0) * 10)))
            else:
                bid = max(pax_price, rec_price)

            # Расчёт цикла: подача по дорогам + поездка + простой + холостой возврат
            road_pickup_m = pickup_m * ROAD_FACTOR
            pickup_s = road_pickup_m / PICKUP_SPEED_MPS
            idle_s = self._estimate_idle_seconds(to_zone, ts)
            deadhead_s = self._estimate_deadhead_seconds(to_zone, ts)

            p_win = self.estimate_bid_win_prob(pax_price, rec_price, bid)
            expected_price = pax_price + (bid - pax_price) * p_win
            cycle_hourly = expected_price / ((pickup_s + trip_dur_s + idle_s + deadhead_s) / 3600.0)
            self.score_cache[oid] = cycle_hourly

            # Порог считаем по предыдущим уникальным заказам до учёта личных фильтров
            hour_threshold = self._effective_threshold(ts, source=source, exclude_oid=oid)
            self._record_unique_score(oid, cycle_hourly)

            # Голосовые фильтры водителя
            screen_pickup_km = pickup_m / 1000.0
            trip_km = trip_dist_m / 1000.0
            trip_min = trip_dur_s / 60.0

            if pax_price < self.state.min_price:
                return OrderDecision(oid, False, False, "ignore", bid, "", f"Цена {pax_price} ₽ ниже фильтра {self.state.min_price} ₽", cycle_hourly)
            if screen_pickup_km > self.state.max_pickup_km:
                return OrderDecision(
                    oid, False, False, "ignore", bid, "",
                    f"Подача {screen_pickup_km:.1f} км дальше фильтра {self.state.max_pickup_km:.1f} км", cycle_hourly
                )
            if self.state.min_trip_km > 0.0 and trip_km < self.state.min_trip_km:
                return OrderDecision(
                    oid, False, False, "ignore", bid, "",
                    f"Поездка {trip_km:.1f} км короче фильтра {self.state.min_trip_km:.1f} км", cycle_hourly
                )
            if self.state.max_trip_km > 0.0 and trip_km > self.state.max_trip_km:
                return OrderDecision(
                    oid, False, False, "ignore", bid, "",
                    f"Поездка {trip_km:.1f} км длиннее фильтра {self.state.max_trip_km:.1f} км", cycle_hourly
                )
            if self.state.min_trip_min > 0.0 and trip_min < self.state.min_trip_min:
                return OrderDecision(
                    oid, False, False, "ignore", bid, "",
                    f"Поездка {trip_min:.0f} мин короче фильтра {self.state.min_trip_min:.0f} мин", cycle_hourly
                )
            if self.state.max_trip_min > 0.0 and trip_min > self.state.max_trip_min:
                return OrderDecision(
                    oid, False, False, "ignore", bid, "",
                    f"Поездка {trip_min:.0f} мин дольше фильтра {self.state.max_trip_min:.0f} мин", cycle_hourly
                )
            if self.state.target_zone and to_zone != self.state.target_zone:
                return OrderDecision(
                    oid, False, False, "ignore", bid, "",
                    f"Не по пути в целевую зону {self.state.target_zone}", cycle_hourly
                )
            if to_zone and to_zone in self.state.excluded_zones:
                return OrderDecision(oid, False, False, "ignore", bid, "", f"Зона {to_zone} в стоп-листе", cycle_hourly)
            if self.state.exclude_outside_city and self.is_outside_city(from_zone, to_zone, trip_dist_m):
                return OrderDecision(oid, False, False, "ignore", bid, "", "Поездка в область (фильтр водителя)", cycle_hourly)
            if self.state.min_hourly > 0 and cycle_hourly < self.state.min_hourly:
                return OrderDecision(
                    oid, False, False, "ignore", bid, "",
                    f"Доходность {cycle_hourly:.0f} ₽/ч ниже фильтра {self.state.min_hourly} ₽/ч", cycle_hourly
                )

            is_profitable = (pax_vs_rec >= self.MIN_PAX_VS_REC) and (cycle_hourly >= hour_threshold)
            if not is_profitable:
                if pax_vs_rec < self.MIN_PAX_VS_REC:
                    rej_reason = f"Занижена цена ({pax_price} из {rec_price} ₽, pax/rec={pax_vs_rec:.2f})"
                else:
                    rej_reason = f"Ниже порога ({cycle_hourly:.0f} < {hour_threshold:.0f} ₽/ч)"
                return OrderDecision(oid, False, False, "ignore", bid, "", rej_reason, cycle_hourly)

            if oid in self.state.announced_orders:
                return OrderDecision(oid, False, True, "recommend", bid, "", "Уже озвучен ранее", cycle_hourly)

            if self.state.quiet:
                return OrderDecision(oid, False, True, "ignore", bid, "", "Тихий режим", cycle_hourly)

            # Короткая реплика для озвучки (строго <= 12 слов)
            pickup_phrase = format_pickup_for_tts(pickup_m)
            zone_prefix = ""
            if to_zone == "other":
                zone_prefix = "Область, "
            elif to_zone:
                zone_prefix = f"Зона {to_zone}, "

            if bid == pax_price:
                phrase = f"{zone_prefix}{pax_price} рублей, подача {pickup_phrase}, бери"
            else:
                phrase = f"{zone_prefix}{pax_price} рублей, подача {pickup_phrase}, ставь {bid}"

            if auto_mark_announced:
                self.mark_announced(oid, ts)

            return OrderDecision(oid, True, True, "recommend", bid, phrase, "Выгодный заказ", cycle_hourly)

        except Exception:
            safe_oid = int(float(order["order_id"])) if isinstance(order, dict) and _safe_float(order.get("order_id")) is not None else -1
            return OrderDecision(safe_oid, False, False, "ignore", 0, "", "Ошибка данных заказа", 0.0)

    def mark_announced(self, oid: int, current_ts: pd.Timestamp) -> None:
        self.state.announced_orders.add(oid)
        self.last_announced_ts = pd.Timestamp(current_ts)
