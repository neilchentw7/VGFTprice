"""高雄果菜運銷公司「行情查詢」（全場）用戶端。每日 07:00 開放查詢當日行情。"""
from __future__ import annotations

import datetime as dt
import html
import re
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .api import ApiError, KINDS, NotPublished

URL = "https://www.khfv.com.tw/pagepub/AppContent.aspx?GP=GP04.01"
MARKET = ("800", "高雄市")
KIND_CODES = {"N04": "V", "N05": "T"}


class Client:
    def __init__(self) -> None:
        self.session = requests.Session()
        retry = Retry(total=3, backoff_factor=2, status_forcelist=(500, 502, 503, 504), allowed_methods=None)
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.headers["User-Agent"] = "vgft-price-monitor/1.0"
        self.hidden: dict[str, str] = {}

    def fetch_day(self, day: dt.date, kind: str, pause: float = 0.4) -> list[dict]:
        if not self.hidden:
            page = self.session.get(URL, timeout=30)
            page.raise_for_status()
            self.hidden = {k: html.unescape(v) for k, v in
                           re.findall(r'type="hidden" name="(__\w+)"[^>]*value="([^"]*)"', page.text)}
        date = f"{day:%Y/%m/%d}"
        form = self.hidden | {
            "__EVENTTARGET": "WR1_1$formCommand",
            "__EVENTARGUMENT": "0",
            "WR1_1$Q_SAQD_QuotationDate_start$T": date,
            "WR1_1$Q_SAQD_QuotationDate_end$T": date,
            "WR1_1$Q_DataSource$C1": "0",
            "WR1_1$Q_CropKind$C1": KIND_CODES[kind],
            "WR1_1$Q_Track$C1": "A",
            "WR1_1$Q_SAQD_ItemCode_XX$T": "",
        }
        resp = self.session.post(URL, data=form, timeout=60)
        resp.raise_for_status()
        time.sleep(pause)
        return parse(resp.text, day, kind)


def parse(page: str, day: dt.date, kind: str, market: tuple[str, str] = MARKET) -> list[dict]:
    where = f"{day} {market[1]} {KINDS[kind]}"
    if "WR1_1$Q_SAQD_QuotationDate_start" not in page:
        raise ApiError(f"{where}：找不到查詢表單，官網版面可能已變動")
    by_code: dict[str, dict] = {}
    for tr in re.findall(r'<tr class="CSS_AWG_Row[AB]">(.*?)</tr>', page, re.S):
        cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip()
                 for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
        if len(cells) == 8 and re.fullmatch(r"\d{4}/\d\d/\d\d", cells[0]) and cells[0] < f"{day:%Y/%m/%d}":
            raise NotPublished(f"{where}：官網只有 {cells[0]} 的行情")
        if len(cells) != 8 or cells[0] != f"{day:%Y/%m/%d}":
            raise ApiError(f"{where}：表格欄位或日期不符：{cells}")
        _, code, name, *numbers = cells
        upper, middle, lower, avg, quantity = (float(n.replace(",", "") or 0) for n in numbers)
        # 有溯源資料的品項可能在總計列之外再列各溯源別小計，只採總計（交易量最大者）。
        if code in by_code and quantity <= by_code[code]["quantity"]:
            continue
        by_code[code] = {
            "date": day.isoformat(), "kind": kind, "crop_code": code,
            "crop_name": _clean_name(name),
            "market_code": market[0], "market_name": market[1],
            "upper": upper, "middle": middle, "lower": lower, "avg": avg, "quantity": quantity,
        }
    return list(by_code.values())


def _clean_name(name: str) -> str:
    """「萵苣菜 其 他」→「萵苣菜-其他」：第一個空白分隔品名與品種，其餘是排版空白。"""
    head, *rest = name.split()
    return f"{head}-{''.join(rest)}" if rest else head
