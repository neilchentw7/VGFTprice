"""屏東市農會果菜市場「行情查詢」用戶端。與高雄官網同一套系統，但每頁 20 筆且只有 HTTP。"""
from __future__ import annotations

import datetime as dt
import html
import re
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import khfv
from .api import ApiError

URL = "http://www.ptf.org.tw/pagepub/AppContent.aspx?GP=GP04.01"
MARKET = ("900", "屏東市")
ALL, FRUIT = "", "SAIT_A"


class Client:
    def __init__(self) -> None:
        self.session = requests.Session()
        retry = Retry(total=3, backoff_factor=2, status_forcelist=(500, 502, 503, 504), allowed_methods=None)
        self.session.mount("http://", HTTPAdapter(max_retries=retry))
        self.session.headers["User-Agent"] = "vgft-price-monitor/1.0"
        self.start_page = ""

    def fetch_day(self, day: dt.date, kind: str, pause: float = 0.2) -> list[dict]:
        """官網的蔬菜拆成五類，所以蔬菜以「全部扣掉水果類」取得。"""
        fruit = self._query(day, "N05", FRUIT, pause)
        if kind == "N05":
            return fruit
        codes = {r["crop_code"] for r in fruit}
        return [r for r in self._query(day, "N04", ALL, pause) if r["crop_code"] not in codes]

    def _query(self, day: dt.date, kind: str, item_type: str, pause: float) -> list[dict]:
        if not self.start_page:
            page = self.session.get(URL, timeout=(15, 60))
            page.raise_for_status()
            self.start_page = page.text
        fields = {
            "WR1_1$Q_SAQD_QuotationDate_start$T": f"{day:%Y/%m/%d}",
            "WR1_1$Q_SAQD_QuotationDate_end$T": f"{day:%Y/%m/%d}",
            "WR1_1$Q_ItemType$C1": item_type,
        }
        page = self._post(self.start_page, "WR1_1$formCommand", "0", fields, pause)
        rows = khfv.parse(page, day, kind, MARKET)
        summary = re.search(r"頁\s*1/\s*(\d+)\s*\(共\s*(\d+)\s*筆", page)
        if not summary:
            if len(rows) >= 20:
                raise ApiError(f"{day} 屏東市：找不到總筆數，無法確認資料完整")
            return rows
        for index in range(1, int(summary[1])):
            page = self._post(page, "WR1_1$WG1", f"P#{index}", fields, pause)
            rows += khfv.parse(page, day, kind, MARKET)
        if len({r["crop_code"] for r in rows}) != int(summary[2]):
            raise ApiError(f"{day} 屏東市：取得 {len(rows)} 筆，官網顯示 {summary[2]} 筆")
        return rows

    def _post(self, page: str, target: str, argument: str, fields: dict, pause: float) -> str:
        hidden = {k: html.unescape(v) for k, v in
                  re.findall(r'type="hidden" name="(__\w+)"[^>]*value="([^"]*)"', page)}
        form = hidden | {"__EVENTTARGET": target, "__EVENTARGUMENT": argument} | fields
        resp = self.session.post(URL, data=form, timeout=(15, 60))
        resp.raise_for_status()
        time.sleep(pause)
        return resp.text
