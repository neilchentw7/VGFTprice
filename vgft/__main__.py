from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

import requests

from . import api, dashboard, storage

ROOT = Path(__file__).resolve().parent.parent
TAIPEI = dt.timezone(dt.timedelta(hours=8))


def update(data: Path, start: dt.date, end: dt.date) -> int:
    """逐日抓取，回傳失敗的查詢數。單日失敗不影響其他日子。"""
    session = api.make_session()
    failures = 0
    day = start
    while day <= end:
        rows = []
        for kind, label in api.KINDS.items():
            try:
                rows += api.fetch_day(session, day, kind)
            except (requests.RequestException, api.ApiError, ValueError) as exc:
                failures += 1
                logging.error("%s %s 抓取失敗：%s", day, label, exc)
        changed = storage.save_day(data, day, rows)
        markets = len({r["market_code"] for r in rows})
        logging.info("%s：%d 筆、%d 個市場%s", day, len(rows), markets, "，已更新" if changed else "")
        day += dt.timedelta(days=1)
    return failures


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    today = dt.datetime.now(TAIPEI).date()
    parser = argparse.ArgumentParser(prog="python -m vgft", description="台灣蔬果批發市場行情監控")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    sub = parser.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("update", help="抓取行情（預設最近 4 天，涵蓋官方事後修正）")
    up.add_argument("--days", type=int, default=4)
    up.add_argument("--start", type=dt.date.fromisoformat, help="YYYY-MM-DD，回補歷史用")
    up.add_argument("--end", type=dt.date.fromisoformat, default=today)
    build = sub.add_parser("build", help="產生看板 HTML")
    build.add_argument("--days", type=int, default=90, help="納入最近幾個有資料的日子")
    build.add_argument("--out", type=Path, default=ROOT / "dist" / "index.html")
    args = parser.parse_args()
    if args.cmd == "update":
        start = args.start or args.end - dt.timedelta(days=args.days - 1)
        return 1 if update(args.data, start, args.end) else 0
    dashboard.build(storage.load(args.data, args.days), args.out)
    logging.info("已產生 %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
