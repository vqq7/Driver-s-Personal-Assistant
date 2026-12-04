import argparse
import os

from web.server import run_multiuser_web_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Drivee AI — многопользовательское мобильное демо для Tuna")
    parser.add_argument("--data", default="final_shift", help="Папка с CSV-файлами смены")
    parser.add_argument("--shift-id", type=int, default=None, help="ID конкретной смены по умолчанию")
    parser.add_argument("--driver-id", type=int, default=None, help="ID водителя по умолчанию")
    parser.add_argument("--demand", default=None, help="Опциональный путь к zone_demand.csv")
    parser.add_argument("--distances", default=None, help="Опциональный путь к zone_distances.csv")
    parser.add_argument("--port", type=int, default=8080, help="Локальный порт сервера (по умолчанию 8080)")
    parser.add_argument(
        "--subdomain",
        default="bright-glacier-7849",
        help="Ваш постоянный поддомен в Tuna (по умолчанию bright-glacier-7849)",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Скорость смены для демо (по умолчанию 1.0)")
    parser.add_argument(
        "--max-gap",
        type=float,
        default=4.0,
        help="Макс. пауза между событиями в сек (4.0 — чтобы судьи сразу видели заказы)",
    )
    parser.add_argument("--max-sessions", type=int, default=40, help="Макс. одновременных пользователей")
    args = parser.parse_args()

    if not os.path.exists(os.path.join(args.data, "orders.csv")):
        print(f"⚠️  Не найден файл {os.path.join(args.data, 'orders.csv')}.")
        print("   Укажите правильную папку флагом --data <путь_к_папке_со_сменой>")
        return

    public_url = f"https://{args.subdomain}.a.tuna.free"
    print("=" * 64)
    print(f"🚗 Drivee AI запущен локально на http://127.0.0.1:{args.port}")
    print(f"🌐 Во втором окне терминала запустите туннель:")
    print(f"   tuna http {args.port} --subdomain={args.subdomain}")
    print(f"📱 Постоянная ссылка для QR-кода судей:\n   {public_url}")
    print("=" * 64)

    run_multiuser_web_server(
        data_dir=args.data,
        port=args.port,
        host="0.0.0.0",
        shift_id=args.shift_id,
        driver_id=args.driver_id,
        playback_speed=args.speed,
        max_event_gap_sec=args.max_gap,
        demand_path=args.demand,
        distances_path=args.distances,
        max_sessions=args.max_sessions,
    )


if __name__ == "__main__":
    main()