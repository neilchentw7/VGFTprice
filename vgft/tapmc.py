"""臺北農產運銷公司「單日交易行情查詢」（全場交易行情）用戶端。

涵蓋台北一市與二市。官網註明資料與農糧署行情站同步，結帳後更新；境外主機可連線。
"""
from __future__ import annotations

import datetime as dt
import html
import re
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .api import ApiError, KINDS

URL = "https://www.tapmc.com.tw/Pages/Trans/Price1"
PREFIX = "ctl00$ContentPlaceHolder1$"
MARKETS = {"1": ("109", "台北一"), "2": ("104", "台北二")}
KIND_CODES = {"N04": "V", "N05": "F"}
NO_DATA = "該日尚未結帳或無資料"


class Client:
    def __init__(self) -> None:
        self.session = requests.Session()
        retry = Retry(total=3, backoff_factor=2, status_forcelist=(500, 502, 503, 504), allowed_methods=None)
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.headers["User-Agent"] = "vgft-price-monitor/1.0"
        self.hidden: dict[str, str] = {}

    def fetch_day(self, day: dt.date, kind: str, pause: float = 0.4) -> list[dict]:
        rows = []
        for option, (code, name) in MARKETS.items():
            rows += parse(self._post(day, KIND_CODES[kind], option), day, kind, code, name)
            time.sleep(pause)
        return rows

    def _post(self, day: dt.date, kind: str, market: str) -> str:
        if not self.hidden:
            page = self.session.get(URL, timeout=30)
            page.raise_for_status()
            self.hidden = {k: html.unescape(v) for k, v in
                           re.findall(r'name="(__\w+)"[^>]*value="([^"]*)"', page.text)}
        form = self.hidden | {
            "__EVENTTARGET": PREFIX + "btnQuery",
            "__EVENTARGUMENT": "",
            PREFIX + "txtDate": f"{day.year - 1911}/{day:%m/%d}",
            PREFIX + "DDL_Category": "2",
            PREFIX + "DDL_FV_Code": kind,
            PREFIX + "DDL_Market": market,
        }
        resp = self.session.post(URL, data=form, timeout=60)
        resp.raise_for_status()
        return resp.text


def parse(page: str, day: dt.date, kind: str, market_code: str, market_name: str) -> list[dict]:
    if NO_DATA in page:
        return []
    total = re.search(r"總筆數\s*<span[^>]*>\s*(\d+)", page)
    if not total:
        raise ApiError(f"{day} {market_name} {KINDS[kind]}：找不到行情表，官網版面可能已變動")
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
                 for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        if len(cells) != 8:
            continue
        code, name, variety, *numbers = cells
        avg, quantity, upper, middle, lower = (float(n.replace(",", "") or 0) for n in numbers)
        rows.append({
            "date": day.isoformat(), "kind": kind, "crop_code": code,
            "crop_name": f"{name}-{variety}" if variety else name,
            "market_code": market_code, "market_name": market_name,
            "upper": upper, "middle": middle, "lower": lower, "avg": avg, "quantity": quantity,
        })
    if len(rows) != int(total[1]):
        raise ApiError(f"{day} {market_name} {KINDS[kind]}：解析 {len(rows)} 筆，官網顯示 {total[1]} 筆")
    return _merge_aliases(rows)


def _merge_aliases(rows: list[dict]) -> list[dict]:
    """官網會把同一代號以兩個品種名各列一次（量價相同），只留後列的較細名稱以免重複計量。"""
    by_code: dict[str, dict] = {}
    for row in rows:
        seen = by_code.get(row["crop_code"])
        if seen and (seen["avg"], seen["quantity"]) != (row["avg"], row["quantity"]):
            raise ApiError(f"{row['date']} {row['market_name']} 代號 {row['crop_code']} 有兩組不同量價")
        by_code[row["crop_code"]] = row
    return list(by_code.values())
