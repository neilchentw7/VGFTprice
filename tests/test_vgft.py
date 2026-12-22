import datetime as dt
import json

import pytest

from vgft import api, dashboard, khfv, storage, tapmc

DAY = dt.date(2026, 12, 22)


def raw(crop="LA1", market="109", kind="N04", price=20, name="甘藍-初秋", date="115.12.22"):
    return {"TransDate": date, "TcType": kind, "CropCode": crop, "CropName": name,
            "MarketCode": market, "MarketName": f"市場{market}", "Upper_Price": price,
            "Middle_Price": price, "Lower_Price": price, "Avg_Price": price, "Trans_Quantity": 100}


def test_roc_dates_round_trip():
    assert api.to_roc(DAY) == "115.12.22"
    assert api.from_roc("115.12.22") == DAY


def test_parse_skips_closed_market_and_detects_schema_change():
    assert api.parse_row(raw(name="休市")) is None
    assert api.parse_row(raw(kind="N06")) is None
    with pytest.raises(api.ApiError):
        api.parse_row({"TransDate": "115.12.22"})


def test_truncated_response_falls_back_to_each_market(monkeypatch):
    calls = []

    def fake(session, params, pause):
        calls.append(params.get("MarketName"))
        if "MarketName" not in params:
            return [raw(crop=str(i)) for i in range(api.PAGE_LIMIT)]
        return [raw(market="800")] if params["MarketName"] == "高雄市" else []

    monkeypatch.setattr(api, "_query", fake)
    assert [r["market_code"] for r in api.fetch_day(None, DAY, "N04")] == ["800"]
    assert "市場109" in calls


def test_save_replaces_revised_market_and_keeps_others(tmp_path):
    rows = [api.parse_row(raw(market=m)) for m in ("109", "800")]
    assert storage.save_day(tmp_path, DAY, rows)
    assert not storage.save_day(tmp_path, DAY, rows)
    assert storage.save_day(tmp_path, DAY, [api.parse_row(raw(price=30))])
    df = storage.load(tmp_path)
    assert dict(zip(df["market_code"], df["avg"])) == {"109": 30.0, "800": 20.0}


def test_dashboard_embeds_data_safely(tmp_path):
    storage.save_day(tmp_path, DAY, [api.parse_row(raw(name="</script>"))])
    out = tmp_path / "out.html"
    dashboard.build(storage.load(tmp_path), out)
    text = out.read_text(encoding="utf-8")
    body = text.split('id="data">')[1].split("</script>")[0]
    assert json.loads(body)["crops"][0]["n"] == "</script>"


def taipei_page(*rows, total=None):
    body = "".join("<tr>" + "".join(f'<td class="x">{c}</td>' for c in r) + "</tr>" for r in rows)
    return f'{body}<tr><td colspan="9">總筆數<span class="h">{total or len(rows)}</span></td></tr>'


def test_taipei_page_merges_alias_rows():
    page = taipei_page(["FK41", "甜椒", "彩色種", "86.6", "3,689", "106.3", "89.8", "57.4"],
                       ["FK41", "甜椒", "彩椒紅色", "86.6", "3,689", "106.3", "89.8", "57.4"],
                       ["FA1", "黃秋葵", "", "81.4", "891", "133.5", "78.7", "37.2"])
    rows = tapmc.parse(page, DAY, "N04", "109", "台北一")
    assert [(r["crop_name"], r["quantity"]) for r in rows] == [("甜椒-彩椒紅色", 3689.0), ("黃秋葵", 891.0)]


def test_taipei_page_closed_or_changed():
    assert tapmc.parse(f"alert('{tapmc.NO_DATA}!')", DAY, "N04", "109", "台北一") == []
    with pytest.raises(api.ApiError):
        tapmc.parse("<html>改版</html>", DAY, "N04", "109", "台北一")
    with pytest.raises(api.ApiError):
        tapmc.parse(taipei_page(total=5), DAY, "N04", "109", "台北一")


def kaohsiung_page(*rows):
    body = "".join('<tr class="CSS_AWG_RowA">' + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<input name="WR1_1$Q_SAQD_QuotationDate_start$T">{body}'


def test_kaohsiung_keeps_total_not_traceability_subtotals():
    row = ["2026/12/22", "FF1", "萵苣菜 其 他", "54.8", "45.6", "19.8", "42.3"]
    rows = khfv.parse(kaohsiung_page([*row, "2,067.0"], [*row, "270.0"], [*row, "270.0"]), DAY, "N04")
    assert [(r["crop_name"], r["quantity"]) for r in rows] == [("萵苣菜-其他", 2067.0)]


def test_kaohsiung_closed_wrong_date_or_changed():
    assert khfv.parse(kaohsiung_page(), DAY, "N04") == []
    with pytest.raises(api.ApiError):
        khfv.parse("<html>改版</html>", DAY, "N04")
    with pytest.raises(api.ApiError):
        khfv.parse(kaohsiung_page(["2026/12/21", "FF1", "絲瓜", "1", "1", "1", "1", "1"]), DAY, "N04")


def test_one_source_failing_does_not_block_others(tmp_path, monkeypatch):
    from vgft import __main__ as cli

    def broken(day, kind):
        raise api.ApiError("壞了")

    good = lambda day, kind: [api.parse_row(raw(kind=kind))]
    monkeypatch.setattr(cli, "fetchers", lambda source: {"甲": broken, "乙": good})
    assert cli.update(tmp_path, DAY - dt.timedelta(days=3), DAY, "official") == 4
    assert len(storage.load(tmp_path)) == 8
