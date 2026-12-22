"""農業部資料開放平臺「農產品交易行情」用戶端。

資料集說明：https://data.gov.tw/dataset/8066（政府資料開放授權條款第 1 版）
"""
from __future__ import annotations

import datetime as dt
import logging
import ssl
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

URL = "https://data.moa.gov.tw/api/v1/AgriProductsTransType/"
PAGE_LIMIT = 1000  # 未登入會員時單次查詢的筆數上限，且只能取第一頁
KINDS = {"N04": "蔬菜", "N05": "水果"}
FIELDS = {
    "TransDate": "date",
    "TcType": "kind",
    "CropCode": "crop_code",
    "CropName": "crop_name",
    "MarketCode": "market_code",
    "MarketName": "market_name",
    "Upper_Price": "upper",
    "Middle_Price": "middle",
    "Lower_Price": "lower",
    "Avg_Price": "avg",
    "Trans_Quantity": "quantity",
}
NUMERIC = ("upper", "middle", "lower", "avg", "quantity")

log = logging.getLogger(__name__)


class ApiError(RuntimeError):
    """官方 API 回應不是預期格式，或資料可能被截斷。"""


class NotPublished(ApiError):
    """官網尚未公布所查日期，改回傳較早一個交易日的行情。"""


class _MoaAdapter(HTTPAdapter):
    """官方憑證鏈缺少 Subject Key Identifier，Python 3.13 起的嚴格模式會拒絕。

    這裡只關閉嚴格旗標；憑證鏈與主機名稱仍照常驗證。
    """

    def init_poolmanager(self, *args, **kwargs):
        ctx = ssl.create_default_context()
        ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
        super().init_poolmanager(*args, ssl_context=ctx, **kwargs)


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=2, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://data.moa.gov.tw/", _MoaAdapter(max_retries=retry))
    session.headers["User-Agent"] = "vgft-price-monitor/1.0"
    return session


def to_roc(day: dt.date) -> str:
    return f"{day.year - 1911:03d}.{day.month:02d}.{day.day:02d}"


def from_roc(text: str) -> dt.date:
    year, month, day = text.strip().split(".")
    return dt.date(int(year) + 1911, int(month), int(day))


def parse_row(raw: dict) -> dict | None:
    """轉成內部欄位；休市列與非蔬果列回傳 None。"""
    missing = FIELDS.keys() - raw.keys()
    if missing:
        raise ApiError(f"官方欄位有變動，缺少：{sorted(missing)}")
    row = {ours: raw[theirs] for theirs, ours in FIELDS.items()}
    if row["kind"] not in KINDS or row["crop_name"] == "休市":
        return None
    row["date"] = from_roc(row["date"]).isoformat()
    for key in ("crop_code", "crop_name", "market_code", "market_name"):
        row[key] = str(row[key]).strip()
    for key in NUMERIC:
        row[key] = float(row[key])
    return row


def fetch_day(session: requests.Session, day: dt.date, kind: str, pause: float = 0.3) -> list[dict]:
    """抓單日單一類別的全台行情。達到筆數上限時改為逐市場查詢。"""
    params = {"Start_time": to_roc(day), "End_time": to_roc(day), "TcType": kind}
    rows = _query(session, params, pause)
    if len(rows) >= PAGE_LIMIT:
        from .markets import MARKETS

        names = sorted({r["MarketName"].strip() for r in rows} | set(MARKETS))
        merged = {}
        for name in names:
            part = _query(session, params | {"MarketName": name}, pause)
            if len(part) >= PAGE_LIMIT:
                raise ApiError(f"{day} {name} {kind} 達 {PAGE_LIMIT} 筆上限，資料可能不完整")
            for r in part:
                merged[(r["MarketCode"], r["CropCode"])] = r
        rows = list(merged.values())
    parsed = [p for p in map(parse_row, rows) if p]
    return [p for p in parsed if p["date"] == day.isoformat() and p["kind"] == kind]


def _query(session: requests.Session, params: dict, pause: float) -> list[dict]:
    resp = session.get(URL, params=params, timeout=(10, 60))
    resp.raise_for_status()
    time.sleep(pause)
    body = resp.json()
    if body.get("RS") != "OK" or not isinstance(body.get("Data"), list):
        raise ApiError(f"官方 API 回應異常：{str(body)[:200]}")
    return body["Data"]
