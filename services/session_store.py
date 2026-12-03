import os
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from engine.decision import _norm_zone, _safe_float


class ShiftSessionStore:
    """
    Загружает базу данных смен из папки CSV (включая формат final_shift без shifts.csv
    и без закрытых колонок reaction_ts/status/final_price/cancel_ts) и позволяет
    выбирать и проигрывать отдельные сессии водителей по shift_id.
    """

    LARGE_FILE_BYTES = 45 * 1024 * 1024

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self._feed_path = os.path.join(data_dir, "feed_snapshots.csv")
        self._notif_path = os.path.join(data_dir, "smart_notifications.csv")
        self._orders_path = os.path.join(data_dir, "orders.csv")
        self._shifts_path = os.path.join(data_dir, "shifts.csv")

        self._is_large = (
            (os.path.exists(self._feed_path) and os.path.getsize(self._feed_path) > self.LARGE_FILE_BYTES)
            or (os.path.exists(self._orders_path) and os.path.getsize(self._orders_path) > self.LARGE_FILE_BYTES)
        )

        self._all_feed_df: Optional[pd.DataFrame] = None
        self._all_notif_df: Optional[pd.DataFrame] = None
        self._all_orders_map: Optional[Dict[int, dict]] = None
        self._sessions: List[Dict[str, Any]] = []
        self._sessions_by_id: Dict[int, Dict[str, Any]] = {}

        self._index_sessions()

    @staticmethod
    def _read_ts_csv(path: str, ts_col: str, default_cols: List[str]) -> pd.DataFrame:
        if not os.path.exists(path):
            return pd.DataFrame(columns=default_cols)
        df = pd.read_csv(path, low_memory=False)
        if ts_col in df.columns:
            df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
        return df

    def _index_sessions(self) -> None:
        shifts_meta: Dict[int, Dict[str, Any]] = {}
        if os.path.exists(self._shifts_path):
            sdf = pd.read_csv(self._shifts_path, low_memory=False)
            for row in sdf.to_dict(orient="records"):
                sid_num = _safe_float(row.get("shift_id"))
                if sid_num is None:
                    continue
                sid = int(sid_num)
                did_num = _safe_float(row.get("driver_id"))
                rides_num = _safe_float(row.get("rides"))
                earn_num = _safe_float(row.get("earnings"))
                start_s = str(row.get("shift_start", "") or "")
                end_s = str(row.get("shift_end", "") or "")
                dur_min = 0.0
                try:
                    if start_s and end_s:
                        dur_min = max(0.0, (pd.Timestamp(end_s) - pd.Timestamp(start_s)).total_seconds() / 60.0)
                except Exception:
                    dur_min = 0.0
                shifts_meta[sid] = {
                    "shift_id": sid,
                    "driver_id": int(did_num) if did_num is not None else None,
                    "start_ts": start_s,
                    "end_ts": end_s,
                    "duration_min": round(dur_min, 1),
                    "events_count": None,
                    "zone": "",
                    "hist_rides": int(rides_num) if rides_num is not None else None,
                    "hist_earnings": int(earn_num) if earn_num is not None else None,
                }

        if not self._is_large:
            if os.path.exists(self._orders_path):
                orders_df = pd.read_csv(self._orders_path, low_memory=False)
                self._all_orders_map = {}
                for row in orders_df.to_dict(orient="records"):
                    oid_num = _safe_float(row.get("order_id"))
                    if oid_num is not None:
                        self._all_orders_map[int(oid_num)] = row
            else:
                self._all_orders_map = {}

            self._all_feed_df = self._read_ts_csv(
                self._feed_path,
                "ts",
                ["shift_id", "driver_id", "ts", "driver_zone", "order_ids", "pickup_m"],
            )
            self._all_notif_df = self._read_ts_csv(
                self._notif_path,
                "sent_ts",
                ["shift_id", "driver_id", "sent_ts", "driver_zone", "order_id", "pickup_m"],
            )
            self._build_sessions_from_frames(self._all_feed_df, self._all_notif_df, shifts_meta)
        elif shifts_meta:
            self._sessions = sorted(shifts_meta.values(), key=lambda x: (x["start_ts"], x["shift_id"]))
            self._sessions_by_id = {s["shift_id"]: s for s in self._sessions}
        else:
            self._index_large_without_shifts()

    def _build_sessions_from_frames(
        self,
        feed_df: pd.DataFrame,
        notif_df: pd.DataFrame,
        shifts_meta: Dict[int, Dict[str, Any]],
    ) -> None:
        agg: Dict[int, Dict[str, Any]] = {}

        def _consume(df: pd.DataFrame, ts_col: str) -> None:
            if len(df) == 0 or "shift_id" not in df.columns:
                return
            valid = df.dropna(subset=["shift_id"])
            for sid_raw, grp in valid.groupby("shift_id", sort=False):
                sid_num = _safe_float(sid_raw)
                if sid_num is None:
                    continue
                sid = int(sid_num)
                ts_vals = grp[ts_col].dropna() if ts_col in grp.columns else pd.Series(dtype="datetime64[ns]")
                tmin = pd.Timestamp(ts_vals.min()) if len(ts_vals) > 0 else None
                tmax = pd.Timestamp(ts_vals.max()) if len(ts_vals) > 0 else None
                did = None
                if "driver_id" in grp.columns:
                    dvals = grp["driver_id"].dropna()
                    if len(dvals) > 0:
                        dnum = _safe_float(dvals.iloc[0])
                        if dnum is not None:
                            did = int(dnum)
                zone = ""
                if "driver_zone" in grp.columns:
                    zvals = grp["driver_zone"].dropna()
                    if len(zvals) > 0:
                        zone = _norm_zone(zvals.iloc[0])

                if sid not in agg:
                    agg[sid] = {
                        "shift_id": sid,
                        "driver_id": did,
                        "tmin": tmin,
                        "tmax": tmax,
                        "events_count": len(grp),
                        "zone": zone,
                    }
                else:
                    rec = agg[sid]
                    rec["events_count"] += len(grp)
                    if rec["driver_id"] is None and did is not None:
                        rec["driver_id"] = did
                    if not rec["zone"] and zone:
                        rec["zone"] = zone
                    if tmin is not None and (rec["tmin"] is None or tmin < rec["tmin"]):
                        rec["tmin"] = tmin
                    if tmax is not None and (rec["tmax"] is None or tmax > rec["tmax"]):
                        rec["tmax"] = tmax

        _consume(feed_df, "ts")
        _consume(notif_df, "sent_ts")

        sessions: List[Dict[str, Any]] = []
        for sid, rec in agg.items():
            tmin = rec["tmin"]
            tmax = rec["tmax"]
            dur_min = round(max(0.0, (tmax - tmin).total_seconds() / 60.0), 1) if (tmin and tmax) else 0.0
            meta = shifts_meta.get(sid, {})
            sessions.append({
                "shift_id": sid,
                "driver_id": rec["driver_id"] if rec["driver_id"] is not None else meta.get("driver_id"),
                "start_ts": tmin.strftime("%Y-%m-%d %H:%M:%S") if tmin is not None else meta.get("start_ts", ""),
                "end_ts": tmax.strftime("%Y-%m-%d %H:%M:%S") if tmax is not None else meta.get("end_ts", ""),
                "duration_min": dur_min,
                "events_count": int(rec["events_count"]),
                "zone": rec["zone"],
                "hist_rides": meta.get("hist_rides"),
                "hist_earnings": meta.get("hist_earnings"),
            })

        sessions.sort(key=lambda s: (s["start_ts"], s["shift_id"]))
        self._sessions = sessions
        self._sessions_by_id = {s["shift_id"]: s for s in sessions}

    def _index_large_without_shifts(self) -> None:
        agg: Dict[int, Dict[str, Any]] = {}
        if os.path.exists(self._feed_path):
            for chunk in pd.read_csv(
                self._feed_path,
                usecols=lambda c: c in {"shift_id", "driver_id", "ts", "driver_zone"},
                chunksize=200_000,
                low_memory=False,
            ):
                if "shift_id" not in chunk.columns:
                    break
                chunk["ts"] = pd.to_datetime(chunk["ts"], errors="coerce")
                for sid_raw, grp in chunk.dropna(subset=["shift_id"]).groupby("shift_id", sort=False):
                    sid = int(float(sid_raw))
                    ts_vals = grp["ts"].dropna()
                    tmin = pd.Timestamp(ts_vals.min()) if len(ts_vals) > 0 else None
                    tmax = pd.Timestamp(ts_vals.max()) if len(ts_vals) > 0 else None
                    did = int(float(grp["driver_id"].dropna().iloc[0])) if ("driver_id" in grp and len(grp["driver_id"].dropna()) > 0) else None
                    zone = _norm_zone(grp["driver_zone"].dropna().iloc[0]) if ("driver_zone" in grp and len(grp["driver_zone"].dropna()) > 0) else ""
                    if sid not in agg:
                        agg[sid] = {"shift_id": sid, "driver_id": did, "tmin": tmin, "tmax": tmax, "events_count": len(grp), "zone": zone}
                    else:
                        rec = agg[sid]
                        rec["events_count"] += len(grp)
                        if tmin is not None and (rec["tmin"] is None or tmin < rec["tmin"]):
                            rec["tmin"] = tmin
                        if tmax is not None and (rec["tmax"] is None or tmax > rec["tmax"]):
                            rec["tmax"] = tmax

        sessions: List[Dict[str, Any]] = []
        for sid, rec in agg.items():
            tmin, tmax = rec["tmin"], rec["tmax"]
            dur_min = round(max(0.0, (tmax - tmin).total_seconds() / 60.0), 1) if (tmin and tmax) else 0.0
            sessions.append({
                "shift_id": sid,
                "driver_id": rec["driver_id"],
                "start_ts": tmin.strftime("%Y-%m-%d %H:%M:%S") if tmin is not None else "",
                "end_ts": tmax.strftime("%Y-%m-%d %H:%M:%S") if tmax is not None else "",
                "duration_min": dur_min,
                "events_count": int(rec["events_count"]),
                "zone": rec["zone"],
                "hist_rides": None,
                "hist_earnings": None,
            })
        sessions.sort(key=lambda s: (s["start_ts"], s["shift_id"]))
        self._sessions = sessions
        self._sessions_by_id = {s["shift_id"]: s for s in sessions}

    def list_sessions(self, query: str = "", limit: int = 100) -> List[Dict[str, Any]]:
        q = str(query or "").strip().lower()
        items = self._sessions
        if q:
            items = [
                s for s in items
                if q in str(s["shift_id"]).lower()
                or q in str(s.get("driver_id", "")).lower()
                or q in str(s.get("zone", "")).lower()
                or q in str(s.get("start_ts", "")).lower()
            ]
        return items[:max(1, limit)]

    def total_sessions_count(self) -> int:
        return len(self._sessions)

    def resolve_shift_id(
        self,
        shift_id: Optional[int] = None,
        driver_id: Optional[int] = None,
    ) -> Optional[int]:
        if shift_id is not None:
            if shift_id in self._sessions_by_id or not self._sessions:
                return int(shift_id)
            return None
        if driver_id is not None:
            for s in self._sessions:
                if s.get("driver_id") == int(driver_id):
                    return int(s["shift_id"])
            return None
        if self._sessions:
            return int(self._sessions[0]["shift_id"])
        return None

    def load_session(
        self,
        shift_id: Optional[int] = None,
        driver_id: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[int, dict], Optional[Dict[str, Any]]]:
        target_sid = self.resolve_shift_id(shift_id=shift_id, driver_id=driver_id)
        meta = self._sessions_by_id.get(target_sid) if target_sid is not None else None

        if not self._is_large:
            feed_df = self._all_feed_df.copy() if self._all_feed_df is not None else pd.DataFrame()
            notif_df = self._all_notif_df.copy() if self._all_notif_df is not None else pd.DataFrame()
            if target_sid is not None:
                if len(feed_df) > 0 and "shift_id" in feed_df.columns:
                    feed_df = feed_df[pd.to_numeric(feed_df["shift_id"], errors="coerce") == target_sid].copy()
                if len(notif_df) > 0 and "shift_id" in notif_df.columns:
                    notif_df = notif_df[pd.to_numeric(notif_df["shift_id"], errors="coerce") == target_sid].copy()
            orders_map = dict(self._all_orders_map or {})
            return feed_df, notif_df, orders_map, meta

        feed_parts: List[pd.DataFrame] = []
        if os.path.exists(self._feed_path):
            for chunk in pd.read_csv(self._feed_path, chunksize=200_000, low_memory=False):
                if "ts" in chunk.columns:
                    chunk["ts"] = pd.to_datetime(chunk["ts"], errors="coerce")
                if target_sid is not None and "shift_id" in chunk.columns:
                    sub = chunk[pd.to_numeric(chunk["shift_id"], errors="coerce") == target_sid]
                    if len(sub) > 0:
                        feed_parts.append(sub)
                elif target_sid is None:
                    feed_parts.append(chunk)
        feed_df = pd.concat(feed_parts, ignore_index=True) if feed_parts else pd.DataFrame(columns=["ts", "order_ids", "pickup_m"])

        notif_parts: List[pd.DataFrame] = []
        if os.path.exists(self._notif_path):
            for chunk in pd.read_csv(self._notif_path, chunksize=200_000, low_memory=False):
                if "sent_ts" in chunk.columns:
                    chunk["sent_ts"] = pd.to_datetime(chunk["sent_ts"], errors="coerce")
                if target_sid is not None and "shift_id" in chunk.columns:
                    sub = chunk[pd.to_numeric(chunk["shift_id"], errors="coerce") == target_sid]
                    if len(sub) > 0:
                        notif_parts.append(sub)
                elif target_sid is None:
                    notif_parts.append(chunk)
        notif_df = pd.concat(notif_parts, ignore_index=True) if notif_parts else pd.DataFrame(columns=["sent_ts", "order_id", "pickup_m"])

        needed_oids = set()
        if "order_ids" in feed_df.columns:
            for raw in feed_df["order_ids"].dropna():
                for tok in str(raw).split(";"):
                    tok = tok.strip()
                    if tok and tok.lower() != "nan":
                        num = _safe_float(tok)
                        if num is not None:
                            needed_oids.add(int(num))
        if "order_id" in notif_df.columns:
            for val in notif_df["order_id"].dropna():
                num = _safe_float(val)
                if num is not None:
                    needed_oids.add(int(num))

        orders_map: Dict[int, dict] = {}
        if os.path.exists(self._orders_path) and needed_oids:
            for chunk in pd.read_csv(self._orders_path, chunksize=200_000, low_memory=False):
                sub = chunk[pd.to_numeric(chunk["order_id"], errors="coerce").isin(needed_oids)]
                for row in sub.to_dict(orient="records"):
                    oid_num = _safe_float(row.get("order_id"))
                    if oid_num is not None:
                        orders_map[int(oid_num)] = row

        return feed_df, notif_df, orders_map, meta
