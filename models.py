from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
import pandas as pd


@dataclass
class ValidationRules:
    """Ограничения на числовые значения команд водителя."""
    min_bid_rub: int = 50
    max_bid_rub: int = 50_000
    min_filter_price_rub: int = 50
    max_filter_price_rub: int = 30_000
    min_hourly_rub: int = 200
    max_hourly_rub: int = 10_000
    min_pickup_km: float = 0.2
    max_pickup_km: float = 30.0
    min_trip_km_bound: float = 0.5
    max_trip_km_bound: float = 100.0
    min_goal_rub: int = 200
    max_goal_rub: int = 200_000
    min_expense_rub: int = 10
    max_expense_rub: int = 100_000
    min_zone_id: int = 1
    max_zone_id: int = 100
    valid_zones: Optional[Set[int]] = None


@dataclass
class DriverCommand:
    intent: str
    value: Optional[Any]
    confidence: float
    matched_template: str
    raw_text: str
    clean_text: str
    driver_end_ts: str
    stt_latency_ms: float
    is_valid: bool = True
    error_code: Optional[str] = None
    error_message: Optional[str] = None


@dataclass
class DriverState:
    min_price: int = 0
    max_pickup_km: float = 30.0
    min_hourly: int = 0
    min_trip_km: float = 0.0
    max_trip_km: float = 0.0
    target_zone: Optional[str] = None
    exclude_outside_city: bool = False
    excluded_zones: Set[str] = field(default_factory=set)
    quiet: bool = False
    earnings: int = 0
    expenses: int = 0
    shift_goal: int = 0
    goal_reached_announced: bool = False
    rides_count: int = 0
    active_ride_s: float = 0.0
    announced_orders: Set[int] = field(default_factory=set)
    closed_orders: Set[int] = field(default_factory=set)
    taken_orders: Set[int] = field(default_factory=set)
    current_zone: Optional[str] = None
    last_ride_ts: Optional[pd.Timestamp] = None
    fatigue_warned: bool = False
    idle_hint_sent_ts: Optional[pd.Timestamp] = None

    @property
    def passenger_in_cabin(self) -> bool:
        return self.quiet

    @passenger_in_cabin.setter
    def passenger_in_cabin(self, value: bool) -> None:
        self.quiet = value


@dataclass
class OrderDecision:
    order_id: int
    should_speak: bool
    is_profitable: bool
    action: str
    recommended_bid: int
    speech_text: str
    reason: str
    score_hourly: float


@dataclass
class ShiftContext:
    """Текущее состояние проигрываемой смены, разделяемое между потоками и веб-интерфейсом."""
    shift_start_ts: pd.Timestamp
    current_sim_ts: pd.Timestamp
    selected_shift_id: Optional[int] = None
    selected_driver_id: Optional[int] = None
    active_order_id: Optional[int] = None
    active_order_score: float = 0.0
    active_recommended_bid: Optional[int] = None
    ride_end_sim_ts: Optional[pd.Timestamp] = None
    visible_feed_orders: Set[int] = field(default_factory=set)
    feed_cards: List[Dict[str, Any]] = field(default_factory=list)
    active_smart_notifs: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    my_orders: List[Dict[str, Any]] = field(default_factory=list)
    passenger_messages: List[Dict[str, Any]] = field(default_factory=list)
    active_call: Optional[Dict[str, Any]] = None
    hidden_orders: List[Dict[str, Any]] = field(default_factory=list)
    best_missed_order: Optional[Dict[str, Any]] = None
    event_log: List[Dict[str, Any]] = field(default_factory=list)
    shift_summary: Optional[Dict[str, Any]] = None
    shift_finished: bool = False

    def sim_ts_str(self) -> str:
        return self.current_sim_ts.strftime("%Y-%m-%d %H:%M:%S")
