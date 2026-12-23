import numpy as np
import pandas as pd
import pytest

from vgft import weather


def daily(n=80, end="2026-12-22"):
    index = pd.date_range(end=end, periods=n, freq="D").strftime("%Y-%m-%d")
    rng = np.random.default_rng(0)
    cols = {f"{v}_{p}": rng.uniform(1, 9, n) for v in ("rain", "gust", "temp", "tmin", "sun") for p in weather.PLACES}
    table = pd.DataFrame(cols, index=index)
    return table.assign(near_min=1010.0, near_mean=1012.0, wide_min=1008.0, wide_km=500.0)


def test_grid_index_matches_known_points():
    """以模式自帶的地形高度核對過：玉山 2524 公尺、台北 66 公尺、西螺 36 公尺。"""
    step = 180 / 2560.5
    assert weather.grid_index(90 - step / 2, 0) == 0
    assert weather.grid_index(90 - step * 1.6, 0) == 20
    points = {weather.grid_index(*p) for p in weather.PLACES.values()}
    assert len(points) == len(weather.PLACES) and max(points) < 6599680 / 2


def test_features_only_see_the_day_before():
    table = daily()
    day = pd.Index(["2026-12-20"])
    before = weather.features(table, day)
    changed = table.copy()
    changed.loc["2026-12-20":] *= 5
    pd.testing.assert_frame_equal(before, weather.features(changed, day))
    changed.loc["2026-12-19"] *= 5
    assert not before.equals(weather.features(changed, day))


def test_recent_gap_reuses_last_day_but_not_forever():
    got = weather.features(daily(), pd.Index(["2026-12-23", "2026-12-26", "2026-12-28"]))
    rain = got["wx_rain7_plain"]
    assert rain.iloc[0] == rain.iloc[1]
    assert np.isnan(rain.iloc[2])


def test_typhoon_needs_both_low_pressure_and_gusts():
    table = daily()
    table.loc["2026-12-10", ["near_min", "gust_宜蘭"]] = [980, 35]
    table.loc["2026-12-15", "gust_宜蘭"] = 35
    hit = weather.typhoon_days(table)
    assert list(hit[hit].index) == ["2026-12-10"]
    got = weather.features(table, pd.Index(["2026-12-10", "2026-12-11", "2026-12-14"]))
    assert got["wx_typhoon"].tolist() == [0, 1, 0]
    assert got["wx_since_typhoon"].tolist() == [60, 0, 3]


def test_summary_drops_partial_days():
    hours = pd.date_range("2026-12-01", periods=30, freq="h")
    table = pd.DataFrame(1.0, index=hours, columns=range(len(weather.PLACES)))
    sea = pd.DataFrame(101000.0, index=hours, columns=range(len(weather.GRID)))
    sea.iloc[5, 40] = 95000.0
    out = weather.summarize(dict.fromkeys(("rain", "gust", "temp", "sun"), table), sea)
    assert list(out.index) == ["2026-12-01"]
    assert out["rain_西螺"].iloc[0] == 24
    assert out["wide_min"].iloc[0] == pytest.approx(950)


def test_update_keeps_history_and_refreshes_recent(tmp_path, monkeypatch):
    import datetime as dt

    asked = []

    def fake(start, end):
        asked.append((start, end))
        return daily(end=end.isoformat()).loc[start.isoformat():] + 100

    old = daily(end="2026-12-20")
    path = weather.path_for(tmp_path)
    path.parent.mkdir()
    old.rename_axis("date").to_csv(path)
    monkeypatch.setattr(weather, "fetch", fake)
    assert weather.update(tmp_path, dt.date(2026, 12, 23)) == len(old) + 2
    assert asked == [(dt.date(2026, 12, 16), dt.date(2026, 12, 22))]
    got = weather.load(tmp_path)
    assert got.loc["2026-12-15", "near_min"] == 1010 and got.loc["2026-12-16", "near_min"] == 1110
