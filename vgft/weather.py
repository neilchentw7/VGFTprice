"""產地天氣與颱風：歐洲中期天氣預報中心（ECMWF）9 公里模式的逐時資料，彙整成每日一列。

資料由 Open-Meteo 公開在 AWS（CC BY 4.0），境外主機可連線。每檔為全球 504 小時，
只讀需要的格點。模式資料沒有「颱風」欄位，改以台灣周邊氣壓驟降加上強陣風判斷。
"""
from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BUCKET = "openmeteo/data/ecmwf_ifs"
HOURS = 504  # 每個檔案的時數；檔名編號 = 距 1970-01-01 的時數 // 504
PLACES = {
    "西螺": (23.80, 120.46), "溪湖": (23.96, 120.48), "嘉義": (23.46, 120.30), "台南": (23.10, 120.30),
    "屏東": (22.67, 120.55), "埔里": (23.97, 120.97), "梨山": (24.25, 121.25), "宜蘭": (24.70, 121.70),
    "花蓮": (23.75, 121.45), "台東": (22.80, 121.08), "桃園": (24.90, 121.20), "台北": (25.05, 121.50),
}
REGIONS = {
    "plain": ["西螺", "溪湖", "嘉義", "台南"], "mount": ["梨山", "埔里"], "south": ["屏東"],
    "east": ["宜蘭", "花蓮", "台東"], "north": ["台北", "桃園"],
}
VARIABLES = {"rain": "precipitation", "gust": "wind_gusts_10m", "temp": "temperature_2m", "sun": "shortwave_radiation"}
GRID = np.array([(lat, lon) for lat in range(17, 30) for lon in range(115, 131)], dtype=float)
NEAR = (GRID[:, 0] >= 20) & (GRID[:, 0] <= 27) & (GRID[:, 1] >= 118) & (GRID[:, 1] <= 124)
TAIPEI = dt.timedelta(hours=8)


def grid_index(lat: float, lon: float) -> int:
    """經緯度在 O1280 高斯網格（由北往南逐圈排列）中的位置；只適用北半球。"""
    half = 1280
    step = 180 / (2 * half + 0.5)
    row = round(half - 1 - (lat - step / 2) / step)
    points = 20 + 4 * row
    return 2 * row * row + 18 * row + round((lon % 360) / (360 / points)) % points


def _read(variable: str, chunk: int, points: list[int]) -> np.ndarray:
    import s3fs
    from omfiles import OmFileReader

    fs = s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": "us-west-2"})
    reader = OmFileReader.from_fsspec(fs, f"{BUCKET}/{variable}/chunk_{chunk}.om")
    return np.stack([np.asarray(reader[0:1, i:i + 1]).reshape(-1) for i in points])


def fetch(start: dt.date, end: dt.date) -> pd.DataFrame:
    """抓取 start 至 end（台灣日期，含）的每日天氣。"""
    first = int((pd.Timestamp(start) - TAIPEI).timestamp() // 3600 // HOURS)
    last = int((pd.Timestamp(end) + pd.Timedelta(hours=23) - TAIPEI).timestamp() // 3600 // HOURS)
    spots = [grid_index(*p) for p in PLACES.values()]
    sea = [grid_index(*p) for p in GRID]
    jobs = [(v, c, spots) for v in VARIABLES.values() for c in range(first, last + 1)]
    jobs += [("pressure_msl", c, sea[i:i + 26]) for c in range(first, last + 1) for i in range(0, len(sea), 26)]
    with ThreadPoolExecutor(12) as pool:
        blocks = list(pool.map(lambda job: _read(*job), jobs))

    def hourly(variable):
        by_chunk: dict[int, list] = {}
        for (name, chunk, _), block in zip(jobs, blocks):
            if name == variable:
                by_chunk.setdefault(chunk, []).append(block)
        values = np.concatenate([np.concatenate(by_chunk[c]).T for c in sorted(by_chunk)])
        index = pd.date_range(pd.Timestamp(first * HOURS * 3600, unit="s") + TAIPEI, periods=len(values), freq="h")
        return pd.DataFrame(values, index=index)

    daily = summarize({name: hourly(v) for name, v in VARIABLES.items()}, hourly("pressure_msl"))
    return daily.loc[start.isoformat():end.isoformat()]


def summarize(hourly: dict[str, pd.DataFrame], pressure: pd.DataFrame) -> pd.DataFrame:
    """逐時資料彙整成每日；不滿 24 小時的日子捨棄。"""
    parts = {}
    for name, how in (("rain", "sum"), ("gust", "max"), ("temp", "mean"), ("tmin", "min"), ("sun", "mean")):
        source = hourly["temp" if name == "tmin" else name]
        table = getattr(source.resample("D"), how)()
        table.columns = [f"{name}_{p}" for p in PLACES]
        parts[name] = table
    hpa = pressure / 100
    where = hpa.to_numpy().argmin(axis=1)
    away = np.hypot((GRID[where, 0] - 23.7) * 111, (GRID[where, 1] - 121) * 102)
    near = hpa.loc[:, NEAR]
    parts["low"] = pd.DataFrame({
        "near_min": near.min(axis=1).resample("D").min(), "near_mean": near.mean(axis=1).resample("D").mean(),
        "wide_min": hpa.min(axis=1).resample("D").min(),
        "wide_km": pd.Series(away, hpa.index).resample("D").min(),
    })
    out = pd.concat(parts.values(), axis=1)
    out = out[hpa.iloc[:, 0].resample("D").count() == 24].astype("float64").round(2)
    out.index = out.index.strftime("%Y-%m-%d")
    out.index.name = "date"
    return out


def path_for(root: Path) -> Path:
    return root / "weather" / "daily.csv"


def load(root: Path) -> pd.DataFrame | None:
    path = path_for(root)
    return pd.read_csv(path, index_col="date") if path.exists() else None


def update(root: Path, today: dt.date, start: dt.date | None = None, refresh: int = 5) -> int:
    """補到昨天為止，並重抓最近幾天（模式會以較新的分析取代預報）；回傳寫入的天數。"""
    old = load(root)
    if start is None:
        start = dt.date(2022, 12, 16) if old is None else dt.date.fromisoformat(old.index[-1]) - dt.timedelta(days=refresh - 1)
    new = fetch(start, today - dt.timedelta(days=1))
    if old is not None:
        new = pd.concat([old[~old.index.isin(new.index)], new]).sort_index()
    path = path_for(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.rename_axis("date").to_csv(path, lineterminator="\n")
    return len(new)


def features(daily: pd.DataFrame, dates: pd.Index) -> pd.DataFrame:
    """各預測日可用的天氣特徵，只看到前一天為止；最近幾天缺資料時沿用最後一天，最多三天。"""
    daily = daily.copy()
    daily.index = pd.to_datetime(daily.index)
    daily = daily.asfreq("D")
    f = {}
    for region, places in REGIONS.items():
        rain, gust, temp, tmin, sun = (daily[[f"{v}_{p}" for p in places]].mean(axis=1)
                                       for v in ("rain", "gust", "temp", "tmin", "sun"))
        for n in (1, 3, 7, 14, 30):
            f[f"rain{n}_{region}"] = rain.rolling(n).sum()
        f[f"rainmax30_{region}"] = rain.rolling(30).max()
        f[f"gust3_{region}"] = gust.rolling(3).max()
        f[f"gust14_{region}"] = gust.rolling(14).max()
        f[f"temp3_{region}"] = temp.rolling(3).mean()
        f[f"tempchg_{region}"] = temp.rolling(3).mean() - temp.rolling(14).mean()
        f[f"tmin3_{region}"] = tmin.rolling(3).min()
        f[f"sun7_{region}"] = sun.rolling(7).mean()
    drop = daily["near_min"] - daily["near_mean"].rolling(30, min_periods=8).mean()
    f["low_near"], f["low_near7"], f["low_wide"] = drop, drop.rolling(7).min(), daily["wide_min"]
    f["low_km"] = daily["wide_km"].where(daily["wide_min"] < 1000, 2000)
    hit = typhoon_days(daily)
    order = pd.Series(np.arange(len(daily), dtype=float), daily.index)
    f["typhoon"] = hit.astype(float)
    f["since_typhoon"] = (order - order.where(hit).ffill()).clip(upper=60).fillna(60)
    out = pd.DataFrame(f).add_prefix("wx_").astype("float32")
    ends = pd.to_datetime(dates) - pd.Timedelta(days=1)
    out = out.reindex(ends, method="ffill", tolerance=pd.Timedelta(days=3))
    out.index = dates
    return out


def typhoon_days(daily: pd.DataFrame) -> pd.Series:
    """台灣周邊氣壓比近月平均低 12 百帕以上，且任一地點陣風超過每秒 22 公尺。"""
    drop = daily["near_min"] - daily["near_mean"].rolling(30, min_periods=8).mean()
    return (drop < -12) & (daily.filter(like="gust_").max(axis=1) > 22)
