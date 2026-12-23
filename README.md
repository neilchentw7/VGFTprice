# 台灣蔬果批發行情監控

每天抓取官方公布的蔬果拍賣（批發）行情，存成 CSV，並產生可離線開啟的看板。

## 資料來源

| 來源 | 範圍 | 連線條件 | 狀態 |
|---|---|---|---|
| [臺北農產運銷公司 單日交易行情](https://www.tapmc.com.tw/Pages/Trans/Price1)（`official`，預設） | 台北一市、二市 | 境外主機可用 | 已用真實資料驗證 |
| [高雄果菜運銷公司 行情查詢](https://www.khfv.com.tw/pagepub/AppContent.aspx?GP=GP04.01)（`official`，預設） | 高雄市 | 境外主機可用 | 已用真實資料驗證 |
| [屏東市農會果菜市場 行情查詢](http://www.ptf.org.tw/pagepub/AppContent.aspx?GP=GP04.01)（`official`） | 屏東市 | 只有 HTTP，由 GitHub Actions 抓取 | 官網的水果約一半日子與前一交易日價量完全相同，僅宜參考 |
| [台中果菜運銷公司 本日蔬果批發價](http://www.tcfv.com.tw/service_price.aspx)（`official`） | 台中市 | 只有 HTTP，由 GitHub Actions 抓取 | 只公布最近一個交易日，無法回補歷史 |
| [農業部 農產品交易行情](https://data.gov.tw/dataset/8066)（`moa`） | 全台批發市場 | GitHub 與雲端主機連不上，需從台灣網路執行 | 程式已寫好，尚未用真實資料驗證 |

更新頻率是「官方結帳公布後更新」，不是盤中逐筆報價。

只收每天有更新、且公布的是該市場自己成交價的來源。2026-12-22 檢查後未收：

- 桃園：每日 PDF 有更新，但桃園欄的數字是台北二市與三重的平均，且沒有交易量。
- 新北（三重、板橋）：官網拒絕自動連線。

## 使用

```bash
pip install -r requirements.txt
python -m vgft update                        # 最近 4 天，含官方事後修正
python -m vgft update --start 2026-01-01     # 回補歷史
python -m vgft update --source moa           # 全台（需台灣網路）
python -m vgft build                         # 產生 dist/index.html
```

```python
from pathlib import Path
from vgft.storage import load
df = load(Path("data"))   # pandas DataFrame
```

## 資料欄位

`data/年/日期.csv`，一列為一個市場的一個品項。`kind` 的 N04 是蔬菜、N05 是水果；`upper`、`middle`、`lower`、`avg` 為上、中、下、平均價（元／公斤）；`quantity` 為交易量（公斤）。官網註明草莓、枇杷、石蓮花與「盒裝」品項在部分報表以盒計價，跨品項比較時請留意。

## 價格預測

```bash
python -m vgft forecast          # 有新行情才重訓，寫入 forecast/年/日期.csv
python -m vgft backtest          # 逐期往前驗證（約 15～20 分鐘）
```

`vgft/forecast.py` 以 LightGBM 預測各市場各品項「下一個」與「第 5 個」交易日的平均價，並給出第 10 至第 90 百分位的範圍（實測涵蓋率見下表，略低於名目的 80%）。訓練資料是 `history/`（台北一、二市與高雄市 2023-01-01 至 2026-08-24 的官方行情，欄位同 `data/`，壓縮成年檔）加上 `data/`。台中歷史太短、屏東水果行情常與前一日相同，兩者不預測。只預測近 20 個交易日至少成交 15 日的品項。

輸出欄位：`avg` 為預測當天的實際均價；`h1`、`h5` 為預測均價，`_low`、`_high` 為範圍上下限（元／公斤）。

2025-12-01 至 2026-12-22 逐期往前驗證（每兩個月只用當時以前的資料重訓，參數在 2025 年 7～11 月選定）：

| | 次日 | 第 5 個交易日 |
|---|---|---|
| 平均誤差：假設價格不變 | 16.4% | 24.5% |
| 平均誤差：線性迴歸 | 15.3% | 22.5% |
| 平均誤差：模型 | 14.3% | 21.3% |
| 平均誤差（成交金額加權）：價格不變／線性／模型 | 11.8%／11.8%／10.5% | 21.5%／20.5%／18.9% |
| 漲跌方向正確率：猜會回到五日均價 | 60.7% | 60.3% |
| 漲跌方向正確率：模型 | 66.5% | 66.3% |
| 實際價落在範圍內 | 77.8% | 74.2% |

方向正確率不含價格沒有變動的日子。準確度主要來自價格偏離均價後的回歸；模型沒有天氣、颱風或進口資訊，遇突發供需變化時會失準。

## 自動更新

`.github/workflows/daily-update.yml` 於台灣時間 06:41、09:41、12:41、17:41、22:41 執行（GitHub 排程可能延遲），有新資料才提交。看板附在每次執行結果的 `dashboard` 檔案中。

## 今日採買指南

依所選市場最近一個交易日的行情挑選，菜名與插圖寫在 `vgft/dashboard.html` 的 `DISH`。

- 便宜：當日均價比前 30 個交易日的加權均價低 5% 以上，而且最近 3 個交易日平均也較低。
- 當季：`history/` 完整年份中，該月交易量達全年月平均 1.1 倍以上；便宜的品項中當季優先。
- 不推薦標示進口、盒裝或「其他」的品項，也不推薦成交金額太小的品項。

## 公開網站

看板會隨每次更新發布到 <https://neilchentw7.github.io/VGFTprice/>。首次使用需在 GitHub 的 Settings → Pages，把 Source 設為「GitHub Actions」；尚未開啟時，「發布網站」這一步會失敗，但不影響行情更新。免費方案只有公開的程式庫能使用 GitHub Pages。
