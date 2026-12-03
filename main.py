import argparse
import re
from app.simulator import DriveeAssistantApp


def _sanitize_team_filename(team_name: str) -> str:
    clean = re.sub(r"\s+", "_", team_name.strip())
    clean = re.sub(r"[^\w\-\.А-Яа-яЁё]", "", clean)
    return f"{clean or 'team'}_log.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск ИИ-помощника водителя Drivee")
    parser.add_argument("--data", default="final_shift", help="Путь к папке с CSV-файлами смены")
    parser.add_argument("--shift-id", type=int, default=None, help="ID конкретной смены из БД для проигрывания")
    parser.add_argument("--driver-id", type=int, default=None, help="ID водителя из БД (запускает его первую смену)")
    parser.add_argument("--team", default=None, help="Название команды (автоматически задаёт имя <команда>_log.csv)")
    parser.add_argument("--log", default=None, help="Путь для сохранения выходного лога (по умолчанию log.csv)")
    parser.add_argument("--demand", default=None, help="Опциональный путь к историческому zone_demand.csv")
    parser.add_argument("--distances", default=None, help="Опциональный путь к zone_distances.csv")
    parser.add_argument("--speed", type=float, default=1.0, help="Скорость проигрывания смены (в режиме полуфинала всегда 1.0)")
    parser.add_argument("--max-gap", type=float, default=0.0, help="Макс. пауза между событиями в сек (0 = строго 1:1 реальное время)")
    parser.add_argument("--allow-sim-controls", action="store_true", help="Разрешить паузу/ускорение смены (только для отладки, НЕ для демо)")
    parser.add_argument("--wake", action="store_true", help="Включить обязательное слово активации 'Драйви' (по умолчанию выкл)")
    parser.add_argument("--no-wake", action="store_true", help="Отключить обязательное слово 'Драйви' (значение по умолчанию)")
    parser.add_argument("--strict-utf8", action="store_true", help="Писать log.csv в UTF-8 без BOM (значение по умолчанию)")
    parser.add_argument("--excel-bom", action="store_true", help="Писать log.csv в UTF-8 с BOM для Excel")
    parser.add_argument("--threshold", type=float, default=0.015, help="Порог громкости микрофона")
    parser.add_argument("--port", type=int, default=8080, help="Порт веб-симулятора (0 = отключить веб-интерфейс)")
    args = parser.parse_args()

    if args.log:
        log_path = args.log
    elif args.team:
        log_path = _sanitize_team_filename(args.team)
    else:
        log_path = "log.csv"

    allow_controls = bool(args.allow_sim_controls)
    playback_speed = args.speed if allow_controls else 1.0
    max_gap = args.max_gap if allow_controls else 0.0
    excel_bom = bool(args.excel_bom and not args.strict_utf8)

    app = DriveeAssistantApp(
        data_dir=args.data,
        log_path=log_path,
        playback_speed=playback_speed,
        use_wake_word=bool(args.wake and not args.no_wake),
        web_port=args.port,
        demand_path=args.demand,
        distances_path=args.distances,
        max_event_gap_sec=max_gap,
        excel_bom=excel_bom,
        shift_id=args.shift_id,
        driver_id=args.driver_id,
        allow_sim_controls=allow_controls,
    )
    app.run(silence_threshold=args.threshold)


if __name__ == "__main__":
    main()
