from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path

import requests

from . import api, dashboard, khfv, ptf, storage, tapmc, tcfv

ROOT = Path(__file__).resolve().parent.parent
TAIPEI = dt.timezone(dt.timedelta(hours=8))


MAX_STRAIGHT_FAILURES = 4


def fetchers(source: str) -> dict:
    """來源名稱對應的抓取函式，簽名皆為 (day, kind) -> list[dict]。"""
    if source == "moa":
        session = api.make_session()
        return {"農業部": lambda day, kind: api.fetch_day(session, day, kind)}
    return {
        "台北": tapmc.Client().fetch_day,
        "高雄": khfv.Client().fetch_day,
        "屏東": ptf.Client().fetch_day,
        "台中": tcfv.Client().fetch_day,
    }


def update(data: Path, start: dt.date, end: dt.date, source: str, only: set[str] | None = None) -> int:
    """逐日抓取，回傳失敗的查詢數。

    各來源互不影響；同一來源連續失敗達上限視為連不上，本次不再嘗試。
    """
    active = {name: f for name, f in fetchers(source).items() if not only or name in only}
    straight = dict.fromkeys(active, 0)
    failures = 0
    day = start
    while day <= end and active:
        rows = []
        for name, fetch in list(active.items()):
            for kind, label in api.KINDS.items():
                try:
                    rows += fetch(day, kind)
                    straight[name] = 0
                except api.NotPublished as exc:
                    if day < dt.datetime.now(TAIPEI).date():
                        failures += 1
                        logging.error("%s %s%s 抓取失敗：%s", day, name, label, exc)
                    else:  # 當天凌晨官網尚未公布，屬正常情況
                        logging.info("%s %s%s 尚未公布", day, name, label)
                except (requests.RequestException, api.ApiError, ValueError) as exc:
                    failures += 1
                    straight[name] += 1
                    logging.error("%s %s%s 抓取失敗：%s", day, name, label, exc)
            if straight[name] >= MAX_STRAIGHT_FAILURES:
                logging.error("%s連續 %d 次查詢失敗，本次不再嘗試", name, straight[name])
                del active[name]
        changed = storage.save_day(data, day, rows)
        markets = "、".join(sorted({r["market_name"] for r in rows})) or "無市場"
        logging.info("%s：%d 筆（%s）%s", day, len(rows), markets, "，已更新" if changed else "")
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
    up.add_argument("--source", choices=("official", "moa"), default="official",
                    help="official：各市場官網；moa：農業部全台資料（需台灣網路）")
    up.add_argument("--only", type=lambda s: set(s.split(",")) if s else None,
                    help="只抓指定來源，例如 台北,高雄（可用：台北、高雄、屏東、台中）")
    build = sub.add_parser("build", help="產生看板 HTML")
    build.add_argument("--days", type=int, default=90, help="納入最近幾個有資料的日子")
    build.add_argument("--out", type=Path, default=ROOT / "dist" / "index.html")
    fc = sub.add_parser("forecast", help="訓練模型並預測下一個與第五個交易日的平均價")
    fc.add_argument("--force", action="store_true", help="沒有新行情也重新訓練")
    wx = sub.add_parser("weather", help="抓取產地天氣，補到昨天為止")
    wx.add_argument("--start", type=dt.date.fromisoformat, help="YYYY-MM-DD，回補歷史用")
    bt = sub.add_parser("backtest", help="以逐期往前驗證檢查預測準確度")
    bt.add_argument("--start", default="2025-12-01", help="測試期起始日 YYYY-MM-DD")
    args = parser.parse_args()
    if args.cmd == "update":
        start = args.start or args.end - dt.timedelta(days=args.days - 1)
        return 1 if update(args.data, start, args.end, args.source, args.only) else 0
    root = args.data.parent
    if args.cmd == "weather":
        from . import weather  # 需要 omfiles、s3fs，只在用到時載入

        logging.info("天氣資料共 %d 天", weather.update(root, today, args.start))
        return 0
    if args.cmd in ("forecast", "backtest"):
        from . import forecast, weather  # 需要 lightgbm，只在用到時載入

        if args.cmd == "forecast":
            path = forecast.update(root, args.force)
            logging.info("已產生 %s", path) if path else logging.info("沒有新行情，沿用上次預測")
        else:
            res = forecast.backtest(forecast.build_panel(forecast.load_history(root), weather.load(root)), args.start)
            print(forecast.report(res).to_string())
        return 0
    dashboard.build(storage.load(args.data, args.days), args.out, storage.load_forecast(root),
                    storage.load_archive(root))
    logging.info("已產生 %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
