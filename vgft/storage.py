"""每個交易日一個 CSV：data/2026/2026-12-22.csv。"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

COLUMNS = ["date", "kind", "crop_code", "crop_name", "market_code", "market_name",
           "upper", "middle", "lower", "avg", "quantity"]
TEXT = {c: str for c in COLUMNS[:6]}


def path_for(root: Path, day: dt.date) -> Path:
    return root / str(day.year) / f"{day.isoformat()}.csv"


def save_day(root: Path, day: dt.date, rows: list[dict]) -> bool:
    """合併寫入，回傳內容是否有變。

    以（類別、市場）為單位取代：官方修正過的行情會更新，但某市場暫時查無資料時保留舊值。
    """
    if not rows:
        return False
    path = path_for(root, day)
    new = pd.DataFrame(rows, columns=COLUMNS)
    if path.exists():
        old = pd.read_csv(path, dtype=TEXT)
        fresh = set(zip(new["kind"], new["market_code"]))
        keep = [key not in fresh for key in zip(old["kind"], old["market_code"])]
        new = pd.concat([old[keep], new], ignore_index=True)
    new = new.drop_duplicates(["kind", "market_code", "crop_code"], keep="last")
    new = new.sort_values(["kind", "market_code", "crop_code"])
    text = new.to_csv(index=False, lineterminator="\n")
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def load(root: Path, days: int | None = None) -> pd.DataFrame:
    """讀取最近 days 個有資料的日子（None 為全部）。"""
    files = sorted(root.glob("*/*.csv"))
    if days:
        files = files[-days:]
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat([pd.read_csv(f, dtype=TEXT) for f in files], ignore_index=True)


def load_forecast(root: Path) -> pd.DataFrame | None:
    """讀取最近一次的預測（forecast/年/日期.csv），沒有則為 None。"""
    files = sorted((root / "forecast").glob("*/*.csv"))
    return pd.read_csv(files[-1], dtype=TEXT) if files else None


def load_archive(root: Path) -> pd.DataFrame | None:
    """讀取 history/ 壓縮年檔中判斷當季所需的欄位，沒有則為 None。"""
    files = sorted((root / "history").glob("*.csv.xz"))
    if not files:
        return None
    return pd.concat([pd.read_csv(f, dtype=TEXT, usecols=["date", "crop_code", "quantity"]) for f in files],
                     ignore_index=True)
