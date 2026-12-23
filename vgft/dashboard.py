"""把累積資料轉成單一檔案、可離線開啟的監控看板。"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

TEMPLATE = Path(__file__).with_name("dashboard.html")
TAIPEI = dt.timezone(dt.timedelta(hours=8))


def in_season(history: pd.DataFrame, month: int, ratio: float = 1.1) -> set[str]:
    """該月交易量達全年月平均 ratio 倍以上的品項代號。只用十二個月都有資料的年份，避免偏向某些月份。"""
    when = history["date"].str
    year, mon = when[:4], when[5:7].astype(int)
    full = mon.groupby(year).nunique()
    keep = year.isin(full.index[full == 12])
    total = history[keep].groupby(["crop_code", mon[keep]])["quantity"].sum().unstack(fill_value=0)
    if month not in total:
        return set()
    return set(total.index[total[month] >= ratio * total.sum(axis=1) / 12])


def payload(df: pd.DataFrame, max_crops: int = 500, forecast: pd.DataFrame | None = None,
            history: pd.DataFrame | None = None) -> dict:
    """只收最近 10 個交易日有成交、且成交金額最高的品項，控制檔案大小。"""
    df = df[(df["quantity"] > 0) & (df["avg"] > 0)].copy()
    if df.empty:
        raise ValueError("沒有可用的行情資料，請先執行 update")
    dates = sorted(df["date"].unique())
    df = df[df["crop_code"].isin(df.loc[df["date"].isin(dates[-10:]), "crop_code"])]
    df["value"] = df["avg"] * df["quantity"]
    top = df.groupby("crop_code")["value"].sum().nlargest(max_crops).index
    df = df[df["crop_code"].isin(top)].sort_values("date")
    markets = df.drop_duplicates("market_code", keep="last").sort_values("market_code")
    d_idx = {d: i for i, d in enumerate(dates)}
    m_idx = {m: i for i, m in enumerate(markets["market_code"])}
    ahead: dict[str, list] = {}
    if forecast is not None:
        # 行情已更新但預測還沒跟上的市場不顯示，以免拿舊預測比新價格。
        newest = dict(zip(markets["market_code"], markets["date"]))
        for r in forecast.itertuples():
            if newest.get(r.market_code) == r.date:
                ahead.setdefault(r.crop_code, []).append(
                    [m_idx[r.market_code], r.h1, r.h1_low, r.h1_high, r.h5, r.h5_low, r.h5_high])
    season = set() if history is None else in_season(history, int(dates[-1][5:7]))
    crops = []
    for code in top:
        part = df[df["crop_code"] == code]
        rows = [[d_idx[r.date], m_idx[r.market_code], round(r.avg, 1), round(r.quantity)]
                for r in part.itertuples()]
        # 各市場對同一代號的寫法略有不同，統一採用台北（代號 104、109）的名稱。
        taipei = part[part["market_code"].isin(["104", "109"])]
        last = (part if taipei.empty else taipei).iloc[-1]
        crops.append({"c": code, "n": last["crop_name"], "k": last["kind"], "r": rows, "f": ahead.get(code, []),
                      "s": int(code in season)})
    return {
        "generated": dt.datetime.now(TAIPEI).strftime("%Y-%m-%d %H:%M"),
        "dates": dates,
        "markets": markets["market_name"].tolist(),
        "last": [d_idx[d] for d in markets["date"]],
        "crops": crops,
    }


def build(df: pd.DataFrame, out: Path, forecast: pd.DataFrame | None = None,
          history: pd.DataFrame | None = None) -> None:
    data = json.dumps(payload(df, forecast=forecast, history=history), ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data), encoding="utf-8")
