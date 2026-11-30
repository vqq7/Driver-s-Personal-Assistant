import argparse
from app.simulator import DriveeAssistantApp


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск ИИ-помощника водителя Drivee")
    parser.add_argument("--data", default="drivee_mock_shift", help="Путь к папке с CSV-файлами смены")
    parser.add_argument("--log", default="log.csv", help="Путь для сохранения выходного лога")
    parser.add_argument("--speed", type=float, default=1.0, help="Скорость проигрывания смены (1.0 = реальное время)")
    parser.add_argument("--no-wake", action="store_true", help="Отключить обязательное слово 'Драйви'")
    parser.add_argument("--threshold", type=float, default=0.015, help="Порог громкости микрофона")
    parser.add_argument("--port", type=int, default=8080, help="Порт веб-симулятора (0 = отключить веб-интерфейс)")
    args = parser.parse_args()

    app = DriveeAssistantApp(
        data_dir=args.data,
        log_path=args.log,
        playback_speed=args.speed,
        use_wake_word=not args.no_wake,
        web_port=args.port,
    )
    app.run(silence_threshold=args.threshold)


if __name__ == "__main__":
    main()
