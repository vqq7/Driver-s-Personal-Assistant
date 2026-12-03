import csv
import threading
from typing import Iterable, Optional


class ShiftCsvLogger:
    """
    Потокобезопасная запись событий смены в log.csv строго по 7 колонкам кейса:
    ts, speaker, order_id, action, bid, text, real_ts.
    """

    def __init__(self, log_path: str = "log.csv", excel_bom: bool = False):
        self.log_path = log_path
        self._lock = threading.Lock()
        header_encoding = "utf-8-sig" if excel_bom else "utf-8"

        with open(self.log_path, "w", newline="", encoding=header_encoding) as f:
            writer = csv.writer(f)
            writer.writerow(["ts", "speaker", "order_id", "action", "bid", "text", "real_ts"])

    @staticmethod
    def _clean_text(text: str) -> str:
        return " ".join(str(text or "").split()).strip()

    @staticmethod
    def _fmt_oid(order_id: Optional[int]) -> str:
        if order_id is None:
            return ""
        return str(int(order_id))

    @staticmethod
    def _fmt_bid(bid: Optional[int]) -> str:
        if bid is None:
            return ""
        return str(int(round(bid)))

    def log_driver(
        self,
        sim_ts: str,
        text: str,
        driver_end_real_ts: str,
        order_id: Optional[int] = None,
        bid: Optional[int] = None,
        order_ids: Optional[Iterable[int]] = None,
    ) -> None:
        clean_text = self._clean_text(text)
        oids = [int(x) for x in order_ids if x is not None] if order_ids else ([int(order_id)] if order_id is not None else [])
        bid_str = self._fmt_bid(bid)
        with self._lock, open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if oids:
                for oid in oids:
                    writer.writerow([
                        sim_ts,
                        "driver",
                        self._fmt_oid(oid),
                        "command",
                        bid_str,
                        clean_text,
                        driver_end_real_ts,
                    ])
            else:
                writer.writerow([
                    sim_ts,
                    "driver",
                    "",
                    "command",
                    bid_str,
                    clean_text,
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
        order_ids: Optional[Iterable[int]] = None,
    ) -> None:
        clean_text = self._clean_text(text)
        oids = [int(x) for x in order_ids if x is not None] if order_ids else ([int(order_id)] if order_id is not None else [])
        bid_str = self._fmt_bid(bid)
        with self._lock, open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if oids:
                for oid in oids:
                    writer.writerow([
                        sim_ts,
                        "assistant",
                        self._fmt_oid(oid),
                        action,
                        bid_str,
                        clean_text,
                        real_start_ts,
                    ])
            else:
                writer.writerow([
                    sim_ts,
                    "assistant",
                    "",
                    action,
                    bid_str,
                    clean_text,
                    real_start_ts,
                ])
