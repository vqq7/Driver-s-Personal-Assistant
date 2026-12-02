import csv
import threading
from typing import Optional


class ShiftCsvLogger:
    """
    Потокобезопасная запись событий смены в log.csv строго по 7 колонкам кейса:
    ts, speaker, order_id, action, bid, text, real_ts.
    """

    def __init__(self, log_path: str = "log.csv", excel_bom: bool = True):
        self.log_path = log_path
        self._lock = threading.Lock()
        header_encoding = "utf-8-sig" if excel_bom else "utf-8"

        with open(self.log_path, "w", newline="", encoding=header_encoding) as f:
            writer = csv.writer(f)
            writer.writerow(["ts", "speaker", "order_id", "action", "bid", "text", "real_ts"])

    def log_driver(
        self,
        sim_ts: str,
        text: str,
        driver_end_real_ts: str,
        order_id: Optional[int] = None,
        bid: Optional[int] = None,
    ) -> None:
        with self._lock, open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                sim_ts,
                "driver",
                order_id if order_id is not None else "",
                "command",
                bid if bid is not None else "",
                text,
                driver_end_real_ts,
            ])

    def log_assistant(
        self,
        sim_ts: str,
        text: str,
        real_start_ts: str,
        action: str = "recommend",
        order_id: Optional[int] = None,
        bid: Optional[int] = None,
    ) -> None:
        with self._lock, open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                sim_ts,
                "assistant",
                order_id if order_id is not None else "",
                action,
                bid if bid is not None else "",
                text,
                real_start_ts,
            ])
