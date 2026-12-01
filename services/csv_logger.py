import csv
import json
import threading
from datetime import datetime
from typing import Any, Dict, Optional


class ShiftCsvLogger:
    def __init__(self, log_path: str = "log.csv", detailed_path: str = "detailed_log.csv"):
        self.log_path = log_path
        self.detailed_path = detailed_path
        self._lock = threading.Lock()

        with open(self.log_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["ts", "speaker", "order_id", "action", "bid", "text", "real_ts"])

        with open(self.detailed_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "sim_ts", "speaker", "action", "intent", "order_id", "bid",
                "confidence", "stt_ms", "total_latency_ms", "hourly_rate",
                "earnings", "rides_count", "filters", "text", "driver_end_ts", "assistant_start_ts"
            ])

    @staticmethod
    def _calc_total_latency(start_ts: str, end_ts: str, fallback_ms: float = 0.0) -> float:
        if not start_ts or not end_ts:
            return fallback_ms
        try:
            t0 = datetime.strptime(start_ts, "%Y-%m-%d %H:%M:%S.%f")
            t1 = datetime.strptime(end_ts, "%Y-%m-%d %H:%M:%S.%f")
            return round(max(0.0, (t1 - t0).total_seconds() * 1000.0), 1)
        except Exception:
            return fallback_ms

    def log_driver(
        self,
        sim_ts: str,
        text: str,
        driver_end_real_ts: str,
        order_id: Optional[int] = None,
        bid: Optional[int] = None,
        intent: str = "COMMAND",
        confidence: float = 100.0,
        stt_ms: float = 0.0,
        earnings: int = 0,
        rides_count: int = 0,
        filters_str: str = "",
    ) -> None:
        with self._lock:
            with open(self.log_path, "a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow([
                    sim_ts, "driver",
                    order_id if order_id is not None else "",
                    "command",
                    bid if bid is not None else "",
                    text, driver_end_real_ts,
                ])

            with open(self.detailed_path, "a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow([
                    sim_ts, "driver", "command", intent,
                    order_id if order_id is not None else "",
                    bid if bid is not None else "",
                    confidence, stt_ms, stt_ms, "",
                    earnings, rides_count, filters_str, text, driver_end_real_ts, ""
                ])

    def log_assistant(
        self,
        sim_ts: str,
        text: str,
        real_start_ts: str,
        action: str = "recommend",
        order_id: Optional[int] = None,
        bid: Optional[int] = None,
        intent: str = "",
        driver_end_ts: str = "",
        stt_ms: float = 0.0,
        hourly_rate: Optional[float] = None,
        earnings: int = 0,
        rides_count: int = 0,
        filters_str: str = "",
    ) -> None:
        total_ms = self._calc_total_latency(driver_end_ts, real_start_ts, fallback_ms=stt_ms)
        with self._lock:
            with open(self.log_path, "a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow([
                    sim_ts, "assistant",
                    order_id if order_id is not None else "",
                    action,
                    bid if bid is not None else "",
                    text, real_start_ts,
                ])

            with open(self.detailed_path, "a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow([
                    sim_ts, "assistant", action, intent or action.upper(),
                    order_id if order_id is not None else "",
                    bid if bid is not None else "",
                    100.0, stt_ms, total_ms,
                    round(hourly_rate, 1) if hourly_rate is not None else "",
                    earnings, rides_count, filters_str, text, driver_end_ts, real_start_ts
                ])

    def export_state_json(self, state_dict: Dict[str, Any], path: str = "state.json") -> None:
        with self._lock:
            try:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(state_dict, f, ensure_ascii=False, indent=2)
            except Exception:
                pass
