import argparse
from app.simulator import DriveeAssistantApp


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск ИИ-помощника водителя Drivee")
    parser.add_argument("--data", default="drivee_mock_shift", help="Путь к папке с CSV-файлами базы смен")
    parser.add_argument("--shift-id", type=int, default=None, help="ID конкретной смены из БД для проигрывания")
    parser.add_argument("--driver-id", type=int, default=None, help="ID водителя из БД (запускает его первую смену)")
    parser.add_argument("--log", default="log.csv", help="Путь для сохранения выходного лога")
    parser.add_argument("--demand", default=None, help="Опциональный путь к историческому zone_demand.csv")
    parser.add_argument("--distances", default=None, help="Опциональный путь к zone_distances.csv")
    parser.add_argument("--speed", type=float, default=1.0, help="Скорость проигрывания смены (1.0 = реальное время)")
    parser.add_argument("--max-gap", type=float, default=30.0, help="Макс. пауза между событиями в сек (0 = без ограничения)")
    parser.add_argument("--wake", action="store_true", help="Включить обязательное слово активации 'Драйви' (по умолчанию выкл)")
    parser.add_argument("--no-wake", action="store_true", help="Отключить обязательное слово 'Драйви' (значение по умолчанию)")
    parser.add_argument("--strict-utf8", action="store_true", help="Писать log.csv в UTF-8 без BOM (по умолчанию UTF-8 с BOM для Excel)")
    parser.add_argument("--threshold", type=float, default=0.015, help="Порог громкости микрофона")
    parser.add_argument("--port", type=int, default=8080, help="Порт веб-симулятора (0 = отключить веб-интерфейс)")
    args = parser.parse_args()

    app = DriveeAssistantApp(
        data_dir=args.data,
        log_path=args.log,
        playback_speed=args.speed,
        use_wake_word=bool(args.wake and not args.no_wake),
        web_port=args.port,
        demand_path=args.demand,
        distances_path=args.distances,
        max_event_gap_sec=args.max_gap,
        excel_bom=not args.strict_utf8,
        shift_id=args.shift_id,
        driver_id=args.driver_id,
    )
    app.run(silence_threshold=args.threshold)


if __name__ == "__main__":
    main()
