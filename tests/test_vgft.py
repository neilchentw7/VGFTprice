import datetime as dt
import json

import pandas as pd
import pytest

from vgft import api, dashboard, khfv, ptf, storage, tapmc, tcfv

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


def test_unpublished_today_is_not_a_failure_but_an_old_day_is(tmp_path, monkeypatch):
    from vgft import __main__ as cli

    page = kaohsiung_page(["2026/12/01", "FF1", "絲瓜", "1", "1", "1", "1", "1"])
    monkeypatch.setattr(cli, "fetchers", lambda source: {"高雄": lambda day, kind: khfv.parse(page, day, kind)})
    today = max(dt.datetime.now(cli.TAIPEI).date(), DAY)
    assert cli.update(tmp_path, today, today, "official") == 0
    past = dt.date(2026, 12, 2)
    assert cli.update(tmp_path, past, past, "official") == 2


def test_one_source_failing_does_not_block_others(tmp_path, monkeypatch):
    from vgft import __main__ as cli

    def broken(day, kind):
        raise api.ApiError("壞了")

    good = lambda day, kind: [api.parse_row(raw(kind=kind))]
    monkeypatch.setattr(cli, "fetchers", lambda source: {"甲": broken, "乙": good})
    assert cli.update(tmp_path, DAY - dt.timedelta(days=3), DAY, "official") == 4
    assert len(storage.load(tmp_path)) == 8


def pingtung_page(rows, page=1, pages=1, total=0):
    body = "".join('<tr class="CSS_AWG_RowA">' + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    note = f"頁 {page}/ {pages} (共{total}筆)" if rows else ""
    return f'<input name="WR1_1$Q_SAQD_QuotationDate_start$T">{body}{note}'


def test_pingtung_reads_all_pages_and_splits_kinds(monkeypatch):
    row = lambda code: ["2026/12/22", code, code, "3", "2", "1", "2", "10"]
    client = ptf.Client()
    client.start_page = "x"

    def fake(page, target, argument, fields, pause):
        if fields["WR1_1$Q_ItemType$C1"] == ptf.FRUIT:
            return pingtung_page([row("A1")], 1, 1, 1)
        return pingtung_page([row("LA1")], 2, 2, 2) if argument == "P#1" else pingtung_page([row("A1")], 1, 2, 2)

    monkeypatch.setattr(client, "_post", fake)
    assert [r["crop_code"] for r in client.fetch_day(DAY, "N05")] == ["A1"]
    assert [r["crop_code"] for r in client.fetch_day(DAY, "N04")] == ["LA1"]
    monkeypatch.setattr(client, "_post", lambda *a: pingtung_page([row("A1")], 1, 1, 9))
    with pytest.raises(api.ApiError):
        client.fetch_day(DAY, "N05")


def test_taichung_uses_page_date_and_skips_closed():
    def section(label, cells):
        body = "<li> " + " ".join(f"<div>{c}</div>" for c in cells) + "</li>"
        return f"<!--農產品交易行情({label})_Start-->{body}<!--農產品交易行情({label})_End-->"

    page = ("<span>交易日期：</span> <span>115.12.21</span>"
            + section("水果", ["11", "椰子", "16", "9.5", "7", "15.6", "1683"])
            + section("蔬菜", ["rest", "休市", "0", "0", "0", "0", "0"]))
    client = tcfv.Client()
    client.page = page
    assert client.fetch_day(DAY, "N05") == []
    assert client.fetch_day(dt.date(2026, 12, 21), "N05")[0]["quantity"] == 1683
    assert client.fetch_day(dt.date(2026, 12, 21), "N04") == []
    with pytest.raises(api.ApiError):
        tcfv.parse("<html>改版</html>", "N05")


def test_in_season_uses_full_years_only():
    days = [f"2025-{m:02d}-01" for m in range(1, 13)] + ["2026-12-01"]
    rows = [{"date": d, "crop_code": "冬", "quantity": 50 if d == "2025-12-01" else 10} for d in days]
    rows += [{"date": d, "crop_code": "平", "quantity": 999 if d == "2026-12-01" else 10} for d in days]
    history = pd.DataFrame(rows)
    assert dashboard.in_season(history, 12) == {"冬"}
    assert dashboard.in_season(history, 6) == set()


def test_taichung_blank_page_means_not_published_yet():
    table = lambda rows: "".join(f"<!--農產品交易行情({x})_Start-->{rows}<!--農產品交易行情({x})_End-->" for x in ("水果", "蔬菜"))
    head = "<span>交易日期：</span> <span></span>"
    cells = lambda code: f"<li> <div>{code}</div>" + "<div>0</div>" * 6 + "</li>"
    assert tcfv.parse(head + table(cells("rest")), "N05") == []
    assert tcfv.parse(head + table(""), "N04") == []
    with pytest.raises(api.ApiError):
        tcfv.parse(head + table(cells("11")), "N05")
