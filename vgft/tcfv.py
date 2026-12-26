"""台中果菜運銷公司「本日蔬果批發價」用戶端。

官網只公布最近一個交易日（每日上午 11 時更新），沒有歷史查詢，且只有 HTTP。
"""
from __future__ import annotations

import datetime as dt
import html
import re

import requests

from .api import ApiError, KINDS

URL = "http://www.tcfv.com.tw/service_price.aspx"
MARKET = ("400", "台中市")
SECTIONS = {"N05": "水果", "N04": "蔬菜"}


class Client:
    def __init__(self) -> None:
        self.page = ""

    def fetch_day(self, day: dt.date, kind: str) -> list[dict]:
        if not self.page:
            resp = requests.get(URL, timeout=(15, 60), headers={"User-Agent": "vgft-price-monitor/1.0"})
            resp.raise_for_status()
            self.page = resp.text
        return [r for r in parse(self.page, kind) if r["date"] == day.isoformat()]


def parse(page: str, kind: str) -> list[dict]:
    label = SECTIONS[kind]
    date = re.search(r"交易日期：\s*</span>\s*<span>\s*(?:(\d+)\.(\d+)\.(\d+))?\s*</span>", page)
    section = re.search(rf"農產品交易行情\({label}\)_Start-->(.*?)<!--農產品交易行情\({label}\)_End", page, re.S)
    if not date or not section:
        raise ApiError(f"台中市 {KINDS[kind]}：找不到日期或行情表，官網版面可能已變動")
    if not date[1]:
        # 官網尚未公布時日期留空、行情表只剩休市列；若有行情卻沒日期則不能採用。
        codes = re.findall(r"<li>\s*<div>(.*?)</div>", section[1], re.S)
        if any(code.strip() != "rest" for code in codes):
            raise ApiError(f"台中市 {KINDS[kind]}：有行情但沒有交易日期")
        return []
    year, month, day = map(int, date.groups())
    iso = dt.date(year + 1911, month, day).isoformat()
    by_code = {}
    for item in re.findall(r"<li>(.*?)</li>", section[1], re.S):
        cells = [html.unescape(c).strip() for c in re.findall(r"<div>(.*?)</div>", item, re.S)]
        if len(cells) != 7:
            raise ApiError(f"台中市 {KINDS[kind]}：欄位數不符：{cells}")
        code, name, *numbers = cells
        if code == "rest":
            continue
        upper, middle, lower, avg, quantity = (float(n.replace(",", "") or 0) for n in numbers)
        by_code[code] = {
            "date": iso, "kind": kind, "crop_code": code, "crop_name": name,
            "market_code": MARKET[0], "market_name": MARKET[1],
            "upper": upper, "middle": middle, "lower": lower, "avg": avg, "quantity": quantity,
        }
    return list(by_code.values())
