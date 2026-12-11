import requests
import time
from pathlib import Path
from datetime import datetime, timedelta
import argparse

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw"
BINANCE_BASE = "https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/"
BYBIT_BASE = "https://public.bybit.com/trading/BTCUSDT/"


def download_file(url, local_path):
    """Download a file atomically, returning False for unavailable URLs."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = local_path.with_suffix(local_path.suffix + ".part")
    response = requests.get(url, stream=True, timeout=60)
    if response.status_code != 200:
        return False
    with temporary.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)
    temporary.replace(local_path)
    return True


def download_binance_date(date):
    filename = f"BTCUSDT-aggTrades-{date.strftime('%Y-%m-%d')}.zip"
    path = DATA_DIR / "binance" / filename
    if path.exists():
        return True
    return download_file(BINANCE_BASE + filename, path)


def download_bybit_date(date):
    filename = f"{date.strftime('%Y-%m-%d')}.csv.gz"
    path = DATA_DIR / "bybit" / filename
    if path.exists():
        return True
    return download_file(BYBIT_BASE + filename, path)


def download_range(start_date, end_date, include_bybit=True):
    """Download an inclusive date range; cached files are never re-downloaded."""
    current = start_date
    while current <= end_date:
        binance_ok = download_binance_date(current)
        bybit_ok = download_bybit_date(current) if include_bybit else False
        if not binance_ok and not bybit_ok:
            print(f"No data for {current.date()}")
        current += timedelta(days=1)
        time.sleep(0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download a small local BTC/USDT research dataset.")
    parser.add_argument("--start", type=str, help="First UTC date YYYY-MM-DD")
    parser.add_argument("--end", type=str, help="Last UTC date YYYY-MM-DD inclusive")
    parser.add_argument("--days", type=int, default=3, help="Trailing complete UTC days if --start is omitted (default: 3)")
    parser.add_argument("--binance-only", action="store_true", help="Skip optional Bybit files")
    args = parser.parse_args()

    if args.end:
        end = datetime.strptime(args.end, "%Y-%m-%d")
    else:
        end = (datetime.utcnow() - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    if args.start:
        start = datetime.strptime(args.start, "%Y-%m-%d")
    else:
        if args.days < 1:
            parser.error("--days must be at least 1")
        start = end - timedelta(days=args.days - 1)
    if start > end:
        parser.error("start must not be after end")

    print(f"Downloading UTC dates {start.date()} through {end.date()}")
    download_range(start, end, include_bybit=not args.binance_only)
