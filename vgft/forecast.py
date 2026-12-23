"""以機器學習預測下一個與第五個交易日的平均價。

預測目標是「對今天平均價的對數變動」，由兩個 LightGBM 樹狀模型加權混合，所有品項與市場共用：
迴歸，以及分類（把漲跌幅分成九級，由各級機率推出中位數）。
特徵只用到當天結帳後已知的資訊，天氣只用到前一天；市場以各自的交易日曆計算，不把休市日當成缺資料。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import storage, weather

HORIZONS = (1, 5)
QUANTILES = (0.1, 0.9)
# 台中歷史太短，屏東水果的行情約一半與前一交易日相同，兩者都不納入。
MARKETS = ("109", "104", "800", "900")
STALE = {("900", "N05")}
MIN_TRADED = 15  # 近 20 個市場交易日至少成交幾日才預測

LUNAR_NEW_YEAR = ["2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17", "2027-02-06", "2028-01-26"]
MID_AUTUMN = ["2023-09-29", "2024-09-17", "2025-10-06", "2026-09-25", "2027-09-15", "2028-10-03"]

PARAMS = {
    "objective": "l1", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200,
    "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 5.0,
    "verbosity": -1, "seed": 7, "deterministic": True, "force_row_wise": True,
}
ROUNDS = 400
# 主模型學得較慢、棵數較多，驗證期誤差較小；範圍上下限的模型沿用較快的設定。
MAIN = {"learning_rate": 0.03, "feature_fraction": 0.5}
MAIN_ROUNDS = 900
CLASSES, CLASS_ROUNDS = 9, 130
# 分類所占比例，以 2025 年 3～6 月與 7～11 月兩段驗證期選定。
CLASS_WEIGHT = {1: 0.2, 5: 0.3}
CATEGORICAL = ["market", "crop", "family"]
KEYS = ["date", "market_code", "crop_code", "crop_name", "kind", "avg", "liquid"]


def load_history(root: Path) -> pd.DataFrame:
    """合併 history/ 的壓縮年檔與 data/ 的每日檔；同一天以每日檔為準。"""
    parts = [pd.read_csv(f, dtype=storage.TEXT) for f in sorted((root / "history").glob("*.csv.xz"))]
    daily = storage.load(root / "data")
    if parts:
        old = pd.concat(parts, ignore_index=True)
        seen = set(zip(daily["date"], daily["market_code"], daily["kind"]))
        keep = [k not in seen for k in zip(old["date"], old["market_code"], old["kind"])]
        daily = pd.concat([old[keep], daily], ignore_index=True)
    return daily


def _days_to(dates: pd.DatetimeIndex, events: list[str]) -> np.ndarray:
    """距離最近節日的天數（節前為正），超過 30 天一律視為 30。"""
    gaps = np.stack([(pd.Timestamp(e) - dates).days.to_numpy() for e in events])
    nearest = gaps[np.abs(gaps).argmin(axis=0), np.arange(len(dates))]
    return np.clip(nearest, -30, 30)


def _market_features(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """單一市場的「日期 × 品項」特徵表。"""
    def wide(col):
        return df.pivot(index="date", columns="crop_code", values=col).sort_index()

    avg, qty, up, low, mid = (wide(c) for c in ("avg", "quantity", "upper", "lower", "middle"))
    p, q = np.log(avg), np.log(qty)
    last = p.ffill(limit=5)
    f = {"p": p}
    for n in (1, 2, 3, 5, 10):
        f[f"ret{n}"] = p - last.shift(n)
    for n in (3, 5, 10, 20, 60):
        f[f"dev{n}"] = p - p.rolling(n, min_periods=max(2, n // 3)).mean()
    f["vol20"] = last.diff().rolling(20, min_periods=8).std()
    f["pos20"] = ((p - p.rolling(20, min_periods=8).min())
                  / (p.rolling(20, min_periods=8).max() - p.rolling(20, min_periods=8).min() + 1e-6))
    f["q1"] = q - q.ffill(limit=5).shift(1)
    for n in (5, 20):
        f[f"qdev{n}"] = q - q.rolling(n, min_periods=max(2, n // 3)).mean()
    f["spread"] = (up - low) / avg
    f["level"] = p
    f["volume"] = q
    for n in (4, 6, 7, 8, 12):
        f[f"ret{n}"] = p - last.shift(n)
    for name, part in (("up", np.log(up.where(up > 0))), ("lo", np.log(low.where(low > 0))),
                       ("mid", np.log(mid.where(mid > 0)))):
        f[f"{name}_gap"] = part - p
        f[f"{name}_dev5"] = part - part.rolling(5, min_periods=2).mean()
        f[f"{name}_ret1"] = part - part.ffill(limit=5).shift(1)
    f["vwap_dev5"] = p - np.log((avg * qty).rolling(5, min_periods=2).sum() / qty.rolling(5, min_periods=2).sum())
    f["med_dev10"] = p - p.rolling(10, min_periods=3).median()
    for n in (2, 8):
        f[f"ewm_dev{n}"] = p - p.ewm(halflife=n, ignore_na=True).mean()
    for n in (2, 5):
        f[f"q{n}"] = q - q.ffill(limit=5).shift(n)
    step = last.diff()
    f["autocorr"] = ((step * step.shift(1)).rolling(40, min_periods=15).mean()
                     / (step ** 2).rolling(40, min_periods=15).mean())
    # 同品項過去在同一個星期幾之後的平均次日變動；shift(1) 確保結果當時已知。
    weekday = pd.to_datetime(p.index).dayofweek
    f["weekday_ret"] = (p.shift(-1) - p).clip(-1, 1).groupby(weekday).transform(
        lambda x: x.shift(1).rolling(26, min_periods=6).mean())
    f["traded20"] = p.notna().astype(float).rolling(20, min_periods=20).sum()

    # 去年同期：364 天前的水準，以及去年同期接下來的走勢（皆為過去資料）。
    grid = p.copy()
    grid.index = pd.to_datetime(grid.index)
    grid = grid.asfreq("D").ffill(limit=10).rolling(15, center=True, min_periods=5).median()
    for name, ahead in (("ly_level", 0), ("ly_next2", 2), ("ly_next7", 7), ("ly_next21", 21)):
        past = grid.reindex(pd.to_datetime(p.index) - pd.Timedelta(days=364 - ahead))
        past.index = p.index
        f[name] = past
    for name in ("ly_next2", "ly_next7", "ly_next21"):
        f[name] = f[name] - f["ly_level"]
    f["ly_level"] = p - f["ly_level"]
    for h in HORIZONS:
        f[f"y{h}"] = p.shift(-h) - p
    return f


def build_panel(df: pd.DataFrame, daily_weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """一列為某市場某品項某日，含特徵與未來 h 個交易日的對數變動 y{h}（尚未發生者為空值）。"""
    df = df[(df["avg"] > 0) & (df["quantity"] > 0) & df["market_code"].isin(MARKETS)]
    df = df[[k not in STALE for k in zip(df["market_code"], df["kind"])]]
    out = []
    for market, part in df.groupby("market_code"):
        feats = _market_features(part)
        long = pd.concat({k: v.stack() for k, v in feats.items()}, axis=1)
        long = long[long["p"].notna()].drop(columns="p").reset_index()
        dates = pd.DatetimeIndex(sorted(part["date"].unique()))
        cal = pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"), "dow": dates.dayofweek, "doy": dates.dayofyear,
            "gap": np.r_[1, np.diff(dates).astype("timedelta64[D]").astype(int)],
            "to_newyear": _days_to(dates, LUNAR_NEW_YEAR), "to_midautumn": _days_to(dates, MID_AUTUMN),
        })
        long = long.merge(cal, on="date")
        out.append(long.assign(market_code=market))
    panel = pd.concat(out, ignore_index=True)
    names = df.sort_values("date").drop_duplicates("crop_code", keep="last").set_index("crop_code")
    panel["crop_name"] = panel["crop_code"].map(names["crop_name"])
    panel["kind"] = panel["crop_code"].map(names["kind"])
    panel["avg"] = np.exp(panel["level"])
    panel["liquid"] = panel["traded20"] >= MIN_TRADED

    # 其他市場同品項、同類品項與整個市場當天的狀況。
    for col in ("ret1", "dev5", "dev20", "qdev5"):
        for name, keys in (("other", ["date", "crop_code"]), ("fam", ["date", "market_code", "_fam"]),
                           ("mkt", ["date", "market_code", "kind"])):
            if name == "fam":
                panel["_fam"] = panel["crop_code"].str[:2]
            g = panel.groupby(keys)[col]
            total, n = g.transform("sum"), g.transform("count")
            own = panel[col]
            n = n - own.notna()
            panel[f"{name}_{col}"] = ((total - own.fillna(0)) / n.where(n > 0)).astype("float32")
    mean = panel.groupby(["date", "crop_code"])["level"].transform("mean")
    rel = panel["level"] - mean
    panel["rel_level"] = rel
    ordered = panel.sort_values("date")
    usual = ordered.assign(rel=rel).groupby(["market_code", "crop_code"])["rel"].transform(
        lambda s: s.rolling(20, min_periods=5).mean())
    panel["rel_dev"] = rel - usual
    levels = panel.pivot(index=["date", "crop_code"], columns="market_code", values="level")
    keys = pd.MultiIndex.from_frame(panel[["date", "crop_code"]])
    for code in ("109", "104", "800"):  # 與各主要市場（可晚一個交易日）的價差
        if code in levels:
            other = levels[code].groupby("crop_code").ffill(limit=1)
            panel[f"vs_{code}"] = panel["level"] - other.reindex(keys).to_numpy()
    panel["market"] = panel["market_code"].astype("category")
    panel["crop"] = panel["crop_code"].astype("category")
    panel["family"] = panel["_fam"].astype("category")
    panel = panel.drop(columns="_fam")
    if daily_weather is not None:
        dates = pd.Index(sorted(panel["date"].unique()))
        panel = panel.join(weather.features(daily_weather, dates), on="date")
    floats = panel.select_dtypes("float64").columns.difference(["avg"])
    panel[floats] = panel[floats].astype("float32")
    return panel.sort_values(["date", "market_code", "crop_code"], ignore_index=True)


def features(panel: pd.DataFrame, h: int | None = None) -> list[str]:
    """天氣只給第 5 個交易日的模型用：驗證時對次日沒有幫助，還會讓訓練變慢。"""
    skip = {*KEYS, *(f"y{h}" for h in HORIZONS), "traded20"}
    return [c for c in panel.columns if c not in skip and not (h == 1 and c.startswith("wx_"))]


def fit(train: pd.DataFrame, h: int, quantile: float | None = None, rounds: int | None = None, **extra):
    import lightgbm as lgb

    params = PARAMS | extra
    if quantile is not None:
        params |= {"objective": "quantile", "alpha": quantile}
    cols = features(train, h)
    data = lgb.Dataset(train[cols], train[f"y{h}"].clip(-1.5, 1.5), categorical_feature=CATEGORICAL)
    return lgb.train(params, data, rounds or ROUNDS)


def classify(train: pd.DataFrame, test: pd.DataFrame, h: int) -> np.ndarray:
    """把漲跌幅依歷史分布切成九級做分類，再由各級機率內插出中位數。"""
    import lightgbm as lgb

    y, cols = train[f"y{h}"], features(train, h)
    inner = np.unique(np.quantile(y, np.linspace(0, 1, CLASSES + 1)[1:-1]))
    n = len(inner) + 1
    params = PARAMS | {"objective": "multiclass", "num_class": n, "learning_rate": 0.1, "num_leaves": 31}
    data = lgb.Dataset(train[cols], np.searchsorted(inner, y), categorical_feature=CATEGORICAL)
    prob = lgb.train(params, data, CLASS_ROUNDS).predict(test[cols])
    low = np.r_[np.quantile(y, 0.01), inner]
    high = np.r_[inner, np.quantile(y, 0.99)]
    total = prob.cumsum(axis=1)
    row = np.arange(len(prob))
    k = (total >= 0.5).argmax(axis=1)
    into = (0.5 - (total[row, k] - prob[row, k])) / prob[row, k]
    return low[k] + (high[k] - low[k]) * into


def blended(train: pd.DataFrame, test: pd.DataFrame, h: int) -> pd.DataFrame:
    """迴歸與分類各自的預測，以及混合結果（model）。"""
    out = pd.DataFrame({"reg": fit(train, h, rounds=MAIN_ROUNDS, **MAIN).predict(test[features(test, h)])},
                       index=test.index)
    out["cls"] = classify(train, test, h)
    w = CLASS_WEIGHT[h]
    out["model"] = (1 - w) * out["reg"] + w * out["cls"]
    return out


def usable(panel: pd.DataFrame, h: int, before: str) -> pd.DataFrame:
    """訓練列：結果日（第 h 個交易日）必須早於 before，避免用到測試期的價格。"""
    out = []
    for _, part in panel.groupby("market_code"):
        dates = np.array(sorted(part["date"].unique()))
        known = dates[:np.searchsorted(dates, before)]
        cutoff = known[-h - 1] if len(known) > h else ""
        out.append(part[(part["date"] <= cutoff) & part["liquid"] & part[f"y{h}"].notna()])
    return pd.concat(out)


def linear_baseline(train: pd.DataFrame, test: pd.DataFrame, h: int) -> np.ndarray:
    """對照組：只用「偏離近期均價」的線性迴歸，用來檢查機器學習是否真的多學到東西。"""
    cols = ["ret1", "dev5", "dev20", "qdev5"]
    x = np.c_[np.ones(len(train)), train[cols].fillna(0)]
    beta, *_ = np.linalg.lstsq(x, train[f"y{h}"].clip(-0.7, 0.7).to_numpy(), rcond=None)
    return np.c_[np.ones(len(test)), test[cols].fillna(0)] @ beta


def backtest(panel: pd.DataFrame, start: str, months: int = 2, quantiles: bool = True) -> pd.DataFrame:
    """逐期往前驗證：每 months 個月只用當時以前的資料重訓一次，再預測之後的行情。"""
    edges = pd.date_range(start, panel["date"].max(), freq=f"{months}MS").strftime("%Y-%m-%d").tolist()
    edges.append("9999")
    out = []
    for lo, hi in zip(edges, edges[1:]):
        for h in HORIZONS:
            test = panel[(panel["date"] >= lo) & (panel["date"] < hi) & panel["liquid"] & panel[f"y{h}"].notna()]
            if test.empty:
                continue
            train = usable(panel, h, lo)
            cols = features(panel, h)
            res = test[KEYS + ["dev5", "volume"]].assign(
                h=h, actual=test[f"y{h}"], linear=linear_baseline(train, test, h)).join(blended(train, test, h))
            if quantiles:
                for name, a in zip(("low", "high"), QUANTILES):
                    res[name] = fit(train, h, a).predict(test[cols])
            out.append(res)
            print(f"{lo} h={h} 訓練 {len(train):,} 列、測試 {len(test):,} 列", flush=True)
    return pd.concat(out, ignore_index=True)


def score(res: pd.DataFrame) -> dict:
    """誤差是「預測與實際差幾 %」的平均；w 開頭為以成交金額加權。方向只計價格有變動的列。"""
    y = res["actual"]
    weight = res["avg"] * np.exp(res["volume"])
    moved = y != 0
    preds = {"不變": y * 0, "線性": res["linear"], "分類": res["cls"],
             "迴歸": res["reg"], "模型": res["model"]}
    out = {"筆數": len(res)}
    for name, pred in preds.items():
        err = np.abs(np.exp(pred - y) - 1) * 100
        out[f"誤差%_{name}"] = err.mean()
        out[f"誤差%加權_{name}"] = np.average(err, weights=weight)
    preds["不變"] = -res["dev5"].fillna(0)  # 「不變」沒有方向，改以「回歸五日均價」對照
    for name, pred in preds.items():
        label = "回歸均價" if name == "不變" else name
        out[f"方向%_{label}"] = (np.sign(pred[moved]) == np.sign(y[moved])).mean() * 100
    if "low" in res:
        out["區間涵蓋%"] = y.between(res["low"], res["high"]).mean() * 100
    return out


def report(res: pd.DataFrame) -> pd.DataFrame:
    """各預測期距的整體、分類別與分市場成績。"""
    rows = {}
    for h, part in res.groupby("h"):
        rows[f"第{h}日 全部"] = score(part)
        for col in ("kind", "market_code"):
            for key, g in part.groupby(col):
                rows[f"第{h}日 {key}"] = score(g)
    return pd.DataFrame(rows).T.round(1)


def predict(panel: pd.DataFrame) -> pd.DataFrame:
    """用全部歷史訓練，對各市場最近一個交易日的常態品項預測；價格單位為元／公斤。"""
    latest = panel.groupby("market_code")["date"].transform("max")
    # 超過 10 天沒有新行情的市場不預測。
    fresh = pd.to_datetime(latest) >= pd.Timestamp(panel["date"].max()) - pd.Timedelta(days=10)
    now = panel[(panel["date"] == latest) & fresh & panel["liquid"]]
    out = now[["date", "market_code", "crop_code", "crop_name", "kind", "avg"]].copy()
    out["avg"] = out["avg"].round(2)
    for h in HORIZONS:
        train = usable(panel, h, "9999")
        cols = features(panel, h)
        mid = blended(train, now, h)["model"]
        low, high = (fit(train, h, a).predict(now[cols]) for a in QUANTILES)
        for name, value in (("", mid), ("_low", np.minimum(low, mid)), ("_high", np.maximum(high, mid))):
            out[f"h{h}{name}"] = (now["avg"] * np.exp(value)).round(1)
    return out.reset_index(drop=True)


def _basis(df: pd.DataFrame) -> set:
    return set(df.groupby("market_code")["date"].max().items())


def update(root: Path, force: bool = False) -> Path | None:
    """有新行情才重訓並寫入 forecast/年/日期.csv；沒有新行情回傳 None。"""
    df = load_history(root)
    done = storage.load_forecast(root)
    if done is not None and not force:
        have = df[df["market_code"].isin(set(done["market_code"]))]
        have = have[[k not in STALE for k in zip(have["market_code"], have["kind"])]]
        if _basis(have) == _basis(done):
            return None
    out = predict(build_panel(df, weather.load(root)))
    path = root / "forecast" / out["date"].max()[:4] / f"{out['date'].max()}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, lineterminator="\n")
    return path
