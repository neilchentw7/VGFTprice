import numpy as np
import pandas as pd
import pytest

from vgft import dashboard, forecast, storage


def prices(n=90, markets=("109", "104"), crops=("LA1", "LB1", "A1"), seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-01-01", periods=n + n // 6, freq="D")
    days = [d.strftime("%Y-%m-%d") for d in days if d.dayofweek != 0][:n]
    rows = []
    for m in markets:
        for c in crops:
            level = 30 * np.exp(rng.normal(0, 0.1, len(days)).cumsum() * 0.3)
            for d, p in zip(days, level):
                rows.append([d, "N04" if c[0] == "L" else "N05", c, f"品項{c}", m, f"市場{m}",
                             p * 1.2, p, p * 0.8, p, float(rng.integers(100, 9999))])
    return pd.DataFrame(rows, columns=storage.COLUMNS)


def test_features_do_not_use_the_future():
    df = prices()
    cut = sorted(df["date"].unique())[60]
    changed = df.copy()
    later = changed["date"] > cut
    changed.loc[later, ["upper", "middle", "lower", "avg", "quantity"]] *= 3
    a, b = (forecast.build_panel(x) for x in (df, changed))
    a, b = (x[x["date"] <= cut].reset_index(drop=True) for x in (a, b))
    pd.testing.assert_frame_equal(a[forecast.features(a)], b[forecast.features(b)])


def test_target_is_the_next_trading_day_not_the_next_calendar_day():
    df = prices()
    panel = forecast.build_panel(df)
    one = panel[(panel["market_code"] == "109") & (panel["crop_code"] == "LA1")]
    price = df[(df["market_code"] == "109") & (df["crop_code"] == "LA1")]["avg"].to_numpy()
    assert one["y1"].to_numpy()[:-1] == pytest.approx(np.log(price[1:] / price[:-1]), abs=1e-5)
    assert np.isnan(one["y1"].iloc[-1])


@pytest.mark.parametrize("h", forecast.HORIZONS)
def test_training_rows_end_before_the_test_period(h):
    panel = forecast.build_panel(prices())
    dates = sorted(panel["date"].unique())
    train = forecast.usable(panel, h, dates[60])
    assert train["date"].max() == dates[60 - h - 1]


def test_stale_and_short_markets_are_left_out():
    panel = forecast.build_panel(prices(markets=("109", "900", "400")))
    assert set(panel["market_code"]) == {"109", "900"}
    assert set(panel.loc[panel["market_code"] == "900", "kind"]) == {"N04"}


def test_update_runs_only_on_new_prices_and_feeds_dashboard(tmp_path, monkeypatch):
    for name in ("ROUNDS", "MAIN_ROUNDS", "CLASS_ROUNDS"):
        monkeypatch.setattr(forecast, name, 5)
    monkeypatch.setattr(forecast, "PARAMS", forecast.PARAMS | {"min_data_in_leaf": 5})
    df = prices()
    for day, part in df.groupby("date"):
        storage.save_day(tmp_path / "data", pd.Timestamp(day).date(), part.to_dict("records"))
    path = forecast.update(tmp_path)
    out = pd.read_csv(path)
    assert len(out) == 6
    for h in forecast.HORIZONS:
        assert (out[f"h{h}_low"] <= out[f"h{h}"]).all() and (out[f"h{h}"] <= out[f"h{h}_high"]).all()
    assert forecast.update(tmp_path) is None

    saved = storage.load_forecast(tmp_path)
    crops = dashboard.payload(df, forecast=saved)["crops"]
    assert all(len(c["f"]) == 2 for c in crops)
    stale = saved.assign(date="2025-12-31")
    assert all(c["f"] == [] for c in dashboard.payload(df, forecast=stale)["crops"])


def test_classes_recover_a_clear_relation(monkeypatch):
    """漲多回落、跌深反彈的資料，分類模型推出的中位數應落在正確的方向與幅度。"""
    monkeypatch.setattr(forecast, "PARAMS", forecast.PARAMS | {"min_data_in_leaf": 5})
    rng = np.random.default_rng(1)
    n = 2000
    side = np.where(np.arange(n) % 2, 1.0, -1.0)
    df = pd.DataFrame({"dev5": side * 0.3 + rng.normal(0, 0.01, n), "y1": -side * 0.2 + rng.normal(0, 0.02, n)})
    df = df.assign(**{c: pd.Categorical(["A"] * n) for c in forecast.CATEGORICAL})
    got = forecast.classify(df.iloc[:1500], df.iloc[1500:], 1)
    assert got == pytest.approx(-side[1500:] * 0.2, abs=0.05)


def test_weather_is_only_used_for_the_longer_horizon():
    panel = pd.DataFrame(columns=["dev5", "wx_rain7_plain", "y1", "y5"])
    assert forecast.features(panel, 1) == ["dev5"]
    assert forecast.features(panel, 5) == ["dev5", "wx_rain7_plain"]
