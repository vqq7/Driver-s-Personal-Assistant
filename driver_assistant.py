import csv
import json
import os
import random
import time
from datetime import datetime
import pandas as pd
import importlib

try:
    import pyttsx3
    tts = pyttsx3.init()
    tts.setProperty("rate", 185)
except Exception:
    tts = None

# Храним последние 15 событий в памяти, чтобы сразу отдавать на сайт в state.json
recent_events = []


def save_site_state(bot):
    """Сохраняет текущее состояние водителя и лог в state.json для веб-интерфейса."""
    st = bot.eng.state
    data = {
        "updated_at": datetime.now().strftime("%H:%M:%S"),
        "earnings": st.earnings,
        "rides_count": st.rides_count,
        "quiet_mode": st.passenger_in_cabin,
        "filters": {
            "min_price": st.min_price,
            "max_pickup_km": st.max_pickup_km,
            "excluded_zones": sorted(list(st.excluded_zones)),
        },
        "current_offer": bot.cur_order,
        "active_ride": bot.my_order,
        "last_bid": bot.my_bid,
        "logs": recent_events[-15:],
    }
    try:
        with open("state.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def log(
    source,
    ev,
    intent,
    text,
    end_ts="",
    stt_ms=0.0,
    val="",
    conf=100.0,
    raw="",
    oid="",
    pax_price="",
    bid_price="",
    hourly="",
    status="",
    money=0,
    rides=0,
    flt="",
):
    exists = os.path.exists("log.csv") and os.path.getsize("log.csv") > 0
    now = datetime.now()
    bot_ts = now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    total_ms = stt_ms
    if end_ts:
        try:
            t0 = datetime.strptime(end_ts, "%Y-%m-%d %H:%M:%S.%f")
            total_ms = round((now - t0).total_seconds() * 1000.0, 1)
        except Exception:
            pass
    else:
        end_ts = bot_ts

    row = [
        end_ts, bot_ts, stt_ms, total_ms, source, ev, intent,
        "" if val is None else val, conf, raw,
        "" if oid is None else oid, pax_price, bid_price, hourly, status,
        text, money, rides, flt
    ]

    with open("log.csv", "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow([
                "driver_end_ts", "assistant_ts", "stt_ms", "total_ms",
                "source", "event", "intent", "value", "conf", "raw",
                "order_id", "pax_price", "bid_price", "hourly_rate", "status",
                "tts", "earnings", "rides", "filters"
            ])
        w.writerow(row)

    recent_events.append({
        "time": bot_ts[11:],
        "source": source,
        "event": ev,
        "intent": intent,
        "raw": raw,
        "tts": text,
        "status": status,
    })


def say(text, quiet=False, force=False):
    if not text:
        return
    words = text.split()
    if len(words) > 11:
        text = " ".join(words[:11])

    if quiet and not force:
        print(f"[Drivee - Тихо]: {text}")
        return

    print(f"[Drivee]: {text}")
    if tts:
        try:
            tts.say(text)
            tts.runAndWait()
        except Exception:
            pass
class Bot:
    def __init__(self, eng):
        self.eng = eng
        self.cur_order = None
        self.last_offer_phrase = ""
        self.my_order = None
        self.my_bid = None
        self.start_t = time.time()
        self.rest_t = time.time()
        self.tired = False

    def flt_str(self):
        st = self.eng.state
        z = ",".join(sorted(st.excluded_zones)) if st.excluded_zones else "нет"
        return f"мин={st.min_price}; подача={st.max_pickup_km}; зоны={z}"

    def reply(self, text, source, ev, intent, cmd=None, oid="", pax_p="", bid_p="", hourly="", status="", force=False):
        say(text, quiet=self.eng.state.passenger_in_cabin, force=force)
        log(
            source=source, ev=ev, intent=intent, text=text,
            end_ts=cmd.driver_end_ts if cmd else "",
            stt_ms=cmd.stt_latency_ms if cmd else 0.0,
            val=cmd.value if cmd else "",
            conf=cmd.confidence if cmd else 100.0,
            raw=cmd.raw_text if cmd else "",
            oid=oid, pax_price=pax_p, bid_price=bid_p, hourly=hourly, status=status,
            money=self.eng.state.earnings, rides=self.eng.state.rides_count, flt=self.flt_str(),
        )
        save_site_state(self)

    def on_order(self, order, pickup_m, ts, source="feed"):
        if (time.time() - self.rest_t) / 3600.0 >= 4.0 and not self.tired:
            self.tired = True
            self.reply("Вы четыре часа за рулём, пора отдохнуть", "system", "ALERT", "REST_ADVICE", status="ALERT")

        dec = self.eng.evaluate_order(order, pickup_m, ts, source=source)
        pax_p = order.get("passenger_price", "")
        hr = round(dec.score_hourly, 0)

        if dec.should_speak:
            self.cur_order = dict(order)
            self.cur_order["source"] = source
            self.cur_order["pickup_km"] = round((pickup_m * 1.57) / 1000.0, 1)
            self.cur_order["recommended_bid"] = dec.recommended_bid
            self.my_bid = dec.recommended_bid
            self.last_offer_phrase = dec.speech_text

            prefix = "Смарт-уведомление! " if source == "smartnotif" else ""
            self.reply(prefix + dec.speech_text, source, "OFFER", "RECOMMEND", oid=dec.order_id, pax_p=pax_p, bid_p=dec.recommended_bid, hourly=hr, status="OFFERED")
        else:
            log(source, "SKIP_ORDER", "IGNORE", "", val=dec.reason, oid=dec.order_id, pax_price=pax_p, bid_price=dec.recommended_bid, hourly=hr, status="FILTERED", money=self.eng.state.earnings, rides=self.eng.state.rides_count, flt=self.flt_str())
            save_site_state(self)
    def on_cmd(self, cmd):
        t = cmd.intent
        v = cmd.value
        raw_low = cmd.raw_text.lower()

        if t == "UNKNOWN":
            if any(w in raw_low for w in ("позвони", "набери", "звонок")):
                t = "CALL_PAX"
            elif any(w in raw_low for w in ("напиши", "сообщение", "подъехал", "ожидаю")):
                t = "MSG_PAX"
            elif any(w in raw_low for w in ("повтори", "еще раз", "ещё раз", "что за заказ")):
                t = "REPEAT"

        if t == "UNKNOWN":
            log("voice", "UNKNOWN", "", cmd.driver_end_ts, cmd.stt_latency_ms, conf=cmd.confidence, raw=cmd.raw_text, status="IGNORED", money=self.eng.state.earnings, rides=self.eng.state.rides_count, flt=self.flt_str())
            save_site_state(self)
            return

        if not cmd.is_valid:
            self.reply(cmd.error_message or "Неверная команда", "voice", "ERROR", t, cmd=cmd, status="ERROR", force=True)
            return

        if t == "ACCEPT":
            if not self.cur_order:
                self.reply("Сейчас нет активного предложения", "voice", "CMD", t, cmd=cmd, status="NO_ORDER")
                return
            price = self.my_bid or int(self.cur_order["passenger_price"])
            self.my_order = dict(self.cur_order)
            self.my_order["final_price"] = price
            oid = self.cur_order["order_id"]
            zone = self.cur_order["to_zone"]
            pax_p = self.cur_order["passenger_price"]
            self.cur_order = None
            self.reply(f"Принял за {price} рублей, едем в зону {zone}", "voice", "CMD", t, cmd=cmd, oid=oid, pax_p=pax_p, bid_p=price, status="ACCEPTED")

        elif t == "BID":
            self.my_bid = int(v)
            if not self.cur_order:
                self.reply(f"Запомнил ставку {v} рублей", "voice", "CMD", t, cmd=cmd, bid_p=v, status="BID_SAVED")
                return

            oid = self.cur_order["order_id"]
            pax_p = int(self.cur_order["passenger_price"])
            self.reply(f"Отправил ставку {v} рублей, жду ответ", "voice", "CMD", t, cmd=cmd, oid=oid, pax_p=pax_p, bid_p=v, status="BID_SENT")

            ratio = int(v) / max(pax_p, 1)
            accepted_by_pax = (ratio <= 1.25 and random.random() < 0.8) or (ratio <= 1.05)
            if accepted_by_pax:
                self.my_order = dict(self.cur_order)
                self.my_order["final_price"] = int(v)
                zone = self.cur_order["to_zone"]
                self.cur_order = None
                self.reply(f"Пассажир согласился на {v} рублей! Зона {zone}", "system", "PAX_REPLY", "BID_ACCEPTED", oid=oid, pax_p=pax_p, bid_p=v, status="ACCEPTED")
            else:
                self.cur_order = None
                self.reply("Пассажир выбрал другого водителя, ищу дальше", "system", "PAX_REPLY", "BID_DECLINED", oid=oid, pax_p=pax_p, bid_p=v, status="DECLINED_BY_PAX")

        elif t == "SKIP":
            if self.cur_order:
                oid = self.cur_order["order_id"]
                self.cur_order = None
                self.reply("Пропускаю заказ", "voice", "CMD", t, cmd=cmd, oid=oid, status="SKIPPED")
            elif self.my_order:
                oid = self.my_order["order_id"]
                self.my_order = None
                self.reply("Текущий заказ отменён", "voice", "CMD", t, cmd=cmd, oid=oid, status="CANCELLED")
            else:
                self.reply("Пропускаю", "voice", "CMD", t, cmd=cmd, status="SKIPPED")

        elif t == "REPEAT":
            if self.cur_order and self.last_offer_phrase:
                self.reply(self.last_offer_phrase, "voice", "CMD", t, cmd=cmd, oid=self.cur_order["order_id"], status="REPEATED")
            else:
                self.reply("Активных предложений сейчас нет", "voice", "CMD", t, cmd=cmd, status="NO_ORDER")

        elif t == "CALL_PAX":
            if self.my_order:
                self.reply("Набираю пассажира по громкой связи", "voice", "CMD", t, cmd=cmd, oid=self.my_order["order_id"], status="CALLING_PAX")
            else:
                self.reply("Нет активного заказа для звонка", "voice", "CMD", t, cmd=cmd, status="NO_ORDER")

        elif t == "MSG_PAX":
            if self.my_order:
                self.reply("Написал пассажиру: здравствуйте, я подъехал", "voice", "CMD", t, cmd=cmd, oid=self.my_order["order_id"], status="MSG_SENT")
            else:
                self.reply("Нет активного заказа для сообщения", "voice", "CMD", t, cmd=cmd, status="NO_ORDER")
        elif t == "SET_MIN_PRICE":
            self.eng.state.min_price = int(v)
            self.reply(f"Фильтр: заказы от {v} рублей", "voice", "CMD", t, cmd=cmd, status="FILTER_UPDATED")

        elif t == "SET_MAX_DIST":
            self.eng.state.max_pickup_km = float(v)
            self.reply(f"Фильтр: подача до {v} километров", "voice", "CMD", t, cmd=cmd, status="FILTER_UPDATED")

        elif t == "EXCLUDE_ZONE":
            self.eng.state.excluded_zones.add(str(v))
            self.reply(f"Убрал зону {v} из поиска", "voice", "CMD", t, cmd=cmd, status="FILTER_UPDATED")

        elif t == "RESET_FILTERS":
            self.eng.state.min_price = 0
            self.eng.state.max_pickup_km = 30.0
            self.eng.state.excluded_zones.clear()
            self.reply("Все фильтры сброшены", "voice", "CMD", t, cmd=cmd, status="FILTER_RESET")

        elif t == "PASSENGER_IN":
            self.eng.state.passenger_in_cabin = True
            self.reply("Тихий режим включён, хорошей дороги", "voice", "CMD", t, cmd=cmd, status="RIDE_STARTED", force=True)

        elif t == "PASSENGER_OUT":
            self.eng.state.passenger_in_cabin = False
            if self.my_order:
                m = int(self.my_order.get("final_price", 0))
                oid = self.my_order.get("order_id", "")
                self.eng.state.earnings += m
                self.eng.state.rides_count += 1
                self.my_order = None
                self.reply(f"Поездка завершена, плюс {m} рублей", "voice", "CMD", t, cmd=cmd, oid=oid, pax_p=m, status="COMPLETED", force=True)

                if self.eng.state.rides_count % 3 == 0:
                    self.reply(f"Отличный темп! В кассе уже {self.eng.state.earnings} рублей", "system", "INSIGHT", "SHIFT_SUMMARY", status="INSIGHT")
            else:
                self.reply("Звук включён, ищу заказы", "voice", "CMD", t, cmd=cmd, status="QUIET_OFF", force=True)

        elif t == "QUERY_EARNINGS":
            total = self.eng.state.earnings
            cnt = self.eng.state.rides_count
            avg = int(total / cnt) if cnt > 0 else 0
            self.reply(f"Заработано {total} рублей, заказов {cnt}, средний чек {avg}", "voice", "CMD", t, cmd=cmd, status="INFO")

        elif t == "QUERY_DEMAND":
            best_z, best_r = None, 0.0
            for z, r in self.eng.zone_avg_demand.items():
                if z != "other" and r > best_r:
                    best_r, best_z = r, z
            if best_z:
                self.reply(f"Высокий спрос в зоне {best_z}, коэффициент {best_r:.1f}, советую туда", "voice", "CMD", t, cmd=cmd, status="DEMAND_ADVICE")
            else:
                self.reply("Спрос сейчас ровный по всему городу", "voice", "CMD", t, cmd=cmd, status="DEMAND_ADVICE")

        elif t == "QUERY_STATS":
            if "устал" in raw_low or "перерыв" in raw_low:
                self.rest_t = time.time()
                self.tired = False
                self.reply("Ставлю паузу на отдых, ближайшая парковка впереди", "voice", "CMD", t, cmd=cmd, status="REST_START")
            else:
                h = round((time.time() - self.start_t) / 3600.0, 1)
                self.reply(f"Вы на линии {h} часа, выполнено {self.eng.state.rides_count} поездок", "voice", "CMD", t, cmd=cmd, status="STATS")

        elif t == "WAKE_WORD_OFF":
            self.reply("Работаю без слова Drivee", "voice", "CMD", t, cmd=cmd, status="WAKE_OFF")
        elif t == "WAKE_WORD_ON":
            self.reply("Жду обращение Drivee", "voice", "CMD", t, cmd=cmd, status="WAKE_ON")
if __name__ == "__main__":
    from DecisionEngine import DecisionEngine

    # Проверяем, установлен ли настоящий сберовский GigaAM на текущем компьютере
    has_real_gigaam = False
    try:
        import gigaam
        if hasattr(gigaam, "load_model"):
            has_real_gigaam = True
    except ImportError:
        pass

    # Если GigaAM нет — подставляем лёгкую заглушку, чтобы всё работало с клавиатуры
    if not has_real_gigaam:
        import sys, types
        fake = types.ModuleType("gigaam")
        fake.model = types.SimpleNamespace(load_audio=None)
        fake.preprocess = types.SimpleNamespace(load_audio=None)
        sys.modules["gigaam"] = sys.modules["gigaam.model"] = sys.modules["gigaam.preprocess"] = fake

    stt = importlib.import_module("voice-recognition.stt_gigaam")

    demand = pd.DataFrame([
        {"zone": "1", "slot_start": "2026-11-29 18:00:00", "orders": 20, "drivers_in_feed": 10},
        {"zone": "2", "slot_start": "2026-11-29 18:00:00", "orders": 8,  "drivers_in_feed": 15},
        {"zone": "5", "slot_start": "2026-11-29 18:00:00", "orders": 35, "drivers_in_feed": 12},
    ])

    eng = DecisionEngine(demand)
    bot = Bot(eng)

    # Симулируем входящие заказы: из обычной ленты (feed) и смарт-уведомление (smartnotif)
    orders = [
        {"source": "feed", "order": {"order_id": 101, "passenger_price": 180, "recommended_price": 350, "trip_distance_m": 5000, "trip_duration_s": 700, "to_zone": "2"}, "pickup": 1200.0},
        {"source": "feed", "order": {"order_id": 102, "passenger_price": 460, "recommended_price": 470, "trip_distance_m": 4100, "trip_duration_s": 550, "to_zone": "5"}, "pickup": 280.0},
        {"source": "smartnotif", "order": {"order_id": 103, "passenger_price": 520, "recommended_price": 520, "trip_distance_m": 4800, "trip_duration_s": 600, "to_zone": "1"}, "pickup": 210.0},
    ]

    ts = pd.Timestamp("2026-11-29 18:20:00")
    for item in orders:
        bot.on_order(item["order"], item["pickup"], ts, source=item["source"])

    if has_real_gigaam:
        print("\n[Drivee] Микрофон включён! Говорите команду (Ctrl+C для выхода)")
        voice = stt.ContinuousVoiceAssistant(model_name="v2_ctc", use_wake_word=True)
        voice.listen_forever(on_command=bot.on_cmd)
    else:
        print("\n[Drivee] Вводи команды водителя (примеры: 'ставь 500', 'бери', 'напиши пассажиру', 'пассажир сел', 'пассажир вышел', 'сколько заработал', 'куда поехать'). Выход: exit")
        while True:
            txt = input("Водитель > ").strip()
            if txt.lower() in ("exit", "выход"):
                break
            if not txt:
                continue
            clean = stt.RussianNumberNormalizer.normalize(txt)
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            cmd = stt.FuzzyCommandParser.parse(clean, txt, now_str, stt_latency_ms=35.0)
            bot.on_cmd(cmd)