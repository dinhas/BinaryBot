import requests
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone
import argparse

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw"
BINANCE_BASE = "https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/"
BYBIT_BASE = "https://public.bybit.com/trading/BTCUSDT/"


def download_file(url, local_path):
    """Download a file atomically, printing live progress in MB."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = local_path.with_suffix(local_path.suffix + ".part")
    try:
        response = requests.get(url, stream=True, timeout=60)
        if response.status_code != 200:
            print(f"  HTTP {response.status_code}: not available")
            return False
        total = int(response.headers.get("content-length", 0))
        done = 0
        start = time.time()
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    done += len(chunk)
                    if total:
                        pct = 100 * done / total
                        mb = done / (1024 * 1024)
                        rate = mb / max(time.time() - start, 1e-9)
                        print(f"\r  {mb:8.1f} / {total / (1024 * 1024):.1f} MB ({pct:5.1f}%) at {rate:5.1f} MB/s", end="", flush=True)
        if done == 0:
            print("\r  empty response body, discarding" + " " * 40)
            temporary.unlink(missing_ok=True)
            return False
        print()  # newline after progress line
        temporary.replace(local_path)
        return True
    except requests.RequestException as error:
        print(f"\r  download error: {error}" + " " * 20)
        temporary.unlink(missing_ok=True)
        return False


def _has_cached(source_dir: Path, filename: str) -> bool:
    path = source_dir / filename
    return path.exists() and path.stat().st_size > 0


def _valid_bytes(chunk_count: int) -> bool:
    """A successful download must move at least one chunk."""
    return chunk_count > 0


def download_binance_date(date):
    filename = f"BTCUSDT-aggTrades-{date.strftime('%Y-%m-%d')}.zip"
    path = DATA_DIR / "binance" / filename
    return _has_cached(path.parent, filename) or download_file(BINANCE_BASE + filename, path)


def download_bybit_date(date):
    filename = f"{date.strftime('%Y-%m-%d')}.csv.gz"
    path = DATA_DIR / "bybit" / filename
    if path.exists():
        if path.stat().st_size == 0:
            path.unlink(missing_ok=True)
        else:
            return True
    return download_file(BYBIT_BASE + filename, path)


def download_range(start_date, end_date, include_bybit=True):
    """Download an inclusive date range; cached files are never re-downloaded."""
    days = (end_date - start_date).days + 1
    print(f"Range: {days} day(s), {start_date.date()} -> {end_date.date()}")
    current = start_date
    completed = 0
    while current <= end_date:
        label = current.strftime("%Y-%m-%d")
        print(f"[{completed + 1}/{days}] {label}", flush=True)
        binance_cached = _has_cached(DATA_DIR / "binance", f"BTCUSDT-aggTrades-{label}.zip")
        binance_ok = download_binance_date(current)
        print(f"  binance: {'cached' if binance_cached else 'ok' if binance_ok else 'failed'}", flush=True)
        bybit_ok = download_bybit_date(current) if include_bybit else False
        if include_bybit:
            print(f"  bybit:   {'ok' if bybit_ok else 'skipped/failed'}", flush=True)
        if not binance_ok and not bybit_ok:
            print(f"  -> no data for {label}")
        completed += 1
        current += timedelta(days=1)
        time.sleep(0.5)
    print(f"Finished: {completed}/{days} day(s) processed.")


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
        end = (datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1))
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
