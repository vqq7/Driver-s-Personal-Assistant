from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
import pandas as pd


@dataclass
class ValidationRules:
    """Жесткие ограничения на числовые значения команд водителя."""
    min_bid_rub: int = 50
    max_bid_rub: int = 50_000
    min_filter_price_rub: int = 50
    max_filter_price_rub: int = 30_000
    min_pickup_km: float = 0.2       # 200 метров
    max_pickup_km: float = 30.0      # 30 километров
    min_zone_id: int = 1
    max_zone_id: int = 100
    valid_zones: Optional[Set[int]] = None


@dataclass
class DriverCommand:
    intent: str                           # Код команды: ACCEPT, BID, SKIP и т.д.
    value: Optional[Any]                  # Параметр команды: 200, 3.0, "область" и т.д.
    confidence: float                     # Процент схожести с эталонной командой (0.0 - 100.0)
    matched_template: str                 # С каким эталоном совпала фраза
    raw_text: str                         # Исходный текст от GigaAM
    clean_text: str                       # Текст после нормализации чисел и удаления wake-word
    driver_end_ts: str                    # Точное время окончания речи водителя для log.csv
    stt_latency_ms: float                 # Время работы STT в миллисекундах
    is_valid: bool = True                 # Прошла ли команда проверку границ
    error_code: Optional[str] = None      # Код ошибки (DIST_OUT_OF_RANGE и т.д.)
    error_message: Optional[str] = None   # Короткий ответ для озвучки (< 12 слов)


@dataclass
class DriverState:
    min_price: int = 0
    max_pickup_km: float = 30.0
    excluded_zones: Set[str] = field(default_factory=set)
    exclude_outside_city: bool = False      # Фильтр "в область не беру"
    quiet: bool = False                     # Тихий режим ("пассажир в салоне")
    earnings: int = 0
    rides_count: int = 0
    announced_orders: Set[int] = field(default_factory=set)  # Уже озвученные вслух (чтобы не повторяться)
    closed_orders: Set[int] = field(default_factory=set)     # Уже принятые, со ставкой или пропущенные водителем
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
    should_speak: bool          # Озвучивать ли заказ водителю прямо сейчас
    is_profitable: bool         # Подходит ли заказ под фильтры и порог выгодности
    action: str                 # "recommend" или "ignore"
    recommended_bid: int        # Рекомендуемая ставка, руб
    speech_text: str            # Готовая фраза (строго < 12 слов)
    reason: str                 # Причина для панели скрытых заказов
    score_hourly: float         # Ожидаемый доход в час с учётом среднего простоя, руб/ч


@dataclass
class ShiftContext:
    """Текущее состояние проигрываемой смены, разделяемое между потоками и веб-UI."""
    shift_start_ts: pd.Timestamp
    current_sim_ts: pd.Timestamp
    active_order_id: Optional[int] = None
    active_order_score: float = 0.0
    active_recommended_bid: Optional[int] = None
    visible_feed_orders: Set[int] = field(default_factory=set)
    # Актуальные карточки для UI и выбора лучшего заказа
    feed_cards: List[Dict[str, Any]] = field(default_factory=list)
    active_smart_notifs: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    hidden_orders: List[Dict[str, Any]] = field(default_factory=list)
    event_log: List[Dict[str, Any]] = field(default_factory=list)
    shift_finished: bool = False

    def sim_ts_str(self) -> str:
        return self.current_sim_ts.strftime("%Y-%m-%d %H:%M:%S")
