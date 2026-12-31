# 錄製的鄰車軌跡與模擬換道請求

這次檢查的是 **換道意圖**。測試在電腦上用虛擬 CAN 將打燈、方向盤施力及假想的同側盲點警示交給 Toyota 解析器與 `DesireHelper`。沒有對方向盤發命令，也沒有讓前後車對假想換道做出反應。未核對這輛 2019 年 11 月 Altis 是否有可用的盲點偵測，沒有將任何試驗判斷接回車上。

## 事件選取

[美國交通部 FHWA 公開的 NGSIM](https://doi.org/10.21949/1504477) US-101 南向車流由高處攝影機記錄。使用 2005 年 6 月 15 日洛杉磯上午 7 點 50 分至 8 點 05 分的文字檔。檔案涵蓋 9,529 個 100 毫秒時點，比名義 15 分鐘略長。[資料讀取](../../openpilot/tools/corolla_sil/ngsim.py)驗證了 1,180,598 筆資料，2,169 輛車中有 2,086 輛小客車、53 輛貨車與 30 輛機車。各車幀號連續，沒有同車同幀重複列。主線車道從左到右為 1 至 5，另有輔助道、入口與出口匝道。

[事件選擇和軌跡分析](../../openpilot/tools/corolla_sil/traffic.py)只以小客車作為本車，保留各種鄰車。軌跡文字檔沒有提供方向燈、駕駛施力、盲點警示或駕駛輔助狀態。下列兩類樣本的風險分布差異很大，分開計數。

- **實際換道**。主線小客車跨相鄰車道的標記變化有 681 次。前後各至少 30 筆維持相同車道的有 413 次。再要求本車從車道標記改變前 2.8 秒到改變後 0.5 秒之間，都在量測路段 90 至 530 m 內，保留 308 次。這是已經執行的動作，沒有包含駕駛曾考慮但放棄的換道。
- **保持車道時的假想換道**。選全程在 2 至 4 車道中固定一條、至少 60 筆、車號為 10 的倍數的小客車。在第一個前後有足夠紀錄、符合上述區間要求且本車到達 250 m 的時點，各假設向左、向右一次。87 輛車產生 174 例。沒有假定當時駕駛想換道。

事件選擇使用整段紀錄，警示判斷只使用截至取樣時間的資料。時間零是模擬打燈，2 秒是上述車道標記改變或假想時點。只在 0.50 秒輸入一次方向正確、持續 50 毫秒的模擬施力。警示在 0 至 2 秒間每 50 毫秒輸入一次，中間幀沿用前一個 10 Hz 樣本。

[車型與換道判斷](../../openpilot/tools/corolla_sil/lane_intent.py)採非油電 Corolla TSS2、預設需要駕駛確認、橫向輔助啟用，假設無道路邊緣阻擋、換道機率維持 1。虛擬車速固定為打燈時錄製的速度，鄰車相對位置與評分仍使用原紀錄中每一時點兩車的位置。每個 20 Hz 樣本對應 5 組 100 Hz 虛擬訊框，檢查 CAN 有效性、速度、方向、施力和警示解析。這項測試只能檢查是否發出請求，以及開始後才收到警示時是否仍有請求。模型機率固定會影響請求持續時間。

## 盲點警示的五種假設

用車頭中心當原點，縱向向前為正。相鄰車輛從車頭往後延伸該車記錄的車長，本車假設長 4.63 m。基礎警示區從本車尾後 4 m 到車頭前 2 m，包含邊界。這些距離與時間只是敏感度分析的假設，沒有量測原廠雷達視野或驗證任何硬體偵測能力。

|代號|輸入|
|---|---|
|`absent`|虛擬車沒有盲點偵測訊框，其他條件相同。|
|`delayed`|使用 0.30 秒前的目標車道警示，包含打燈前的觀測。|
|`current`|只看當前已標為目標車道的車，有任何一輛的縱向車身範圍進入警示區就警示。|
|`projected`|同一批目標車道車輛，另用過去 0.50 秒的車頭位置差估算縱向相對速度。假設維持相對速度，兩秒內會進入警示區也警示。|
|`intrusion`|保留上述警示，再納入所有其他車，檢查從當下到兩秒內是否有時刻同時滿足目標車道的橫向範圍與縱向警示區條件。|

最後一項[側向預測](../../openpilot/tools/corolla_sil/traffic_intrusion.py)於看過第 41 例後設計，使用整批資料做開發比較。假設等寬車道，間距約 11.6 英尺，目標車道中心距最左邊界為「車道編號減 0.5」乘以間距。以鄰車半寬擴充目標車道邊界，使用相對道路的有向橫向速度與相對本車的縱向速度，計算未來兩秒在兩個區間內的時間有無交集。不足半秒歷史的車使用零速度外推。投影方法都使用已知的追蹤編號，未模擬換號或漏檢。

**判斷依據**　從施力開始到其後兩秒，在每個紀錄時點對所有已標為目標車道的鄰車計算縱向淨距，取最小值。評分比換道請求觀測多 0.5 秒。令 d 為對車車頭相較本車車頭的前方距離，淨距為 `max(d − 對車車長, −4.63 − d)`。負值代表縱向投影重疊，不能當作實際碰撞或重疊長度。橫向仍可能相距一整條車道。資料字典估計橫向和縱向位置誤差約 0.61 和 1.22 m，兩車差值可能有更大誤差。另有車道標籤時序、追蹤中斷、未完整記錄的車與邊界效應。淨距 2 m 只作描述性分組。

## 模擬結果

[四種基準](research/traffic.csv)共 1,928 列。同一情境內只有硬體與全部訊框輸入一致的組合會共用運算，實際執行 1,119 次。另對 482 個情境各跑一次[加入橫向預測的試驗](research/intrusion.csv)，以 `case` 欄與基準配對。初次讀取訊框時可見尚未湊齊訊號的警告，程式會在每次交付給換道判斷前檢查解析結果。另測十進位邊界捨入修正，567,344 次基礎與縱向預測區間檢查的結果沒有改變。

第一欄的「換道」和「直行」只表示原影片中本車的動作。以下「請求」是模擬期間有提出換道請求的情境數。「≤0、≤2、≤4」是提出請求的情境中，最低縱向淨距落在各個門檻內的數目，單位為公尺，三欄互相包含。「額外阻擋」是無盲點設備時有請求、加入警示後無請求，且淨距全程大於 2 m 的情境數。這些阻擋仍可能有其他理由，不能直接判定為誤報。「事後警示」是換道請求發出後至少有一次警示的情境數，不排除請求前曾有警示又解除。

|原動作|警示方法|請求|≤0|≤2|≤4|額外阻擋|事後警示|
|---|---|---:|---:|---:|---:|---:|---:|
|換道 308 例|無設備|285|9|21|49|0|0|
|換道|延遲 0.30 秒|254|2|4|21|14|4|
|換道|當前車距|262|1|3|26|5|3|
|換道|縱向預測|255|0|1|21|10|3|
|換道|加橫向預測|221|0|1|21|44|30|
|直行 174 例|無設備|144|77|94|106|0|0|
|直行|延遲 0.30 秒|61|10|18|24|7|15|
|直行|當前車距|61|9|16|23|5|15|
|直行|縱向預測|45|1|2|7|7|16|
|直行|加橫向預測|42|0|1|6|9|17|

- **警示遲到有影響。** 在直行組，延遲與即時警示都是 61 次請求，淨距不超過 2 m 時的請求分別有 18 與 16 次。兩組受影響的事件並非完全相同。
- **橫向預測的代價很大。** 在原本換道的 308 例，淨距不超過 2 m 時仍有 1 次請求，額外阻擋從 10 增至 44。直行組則減少 1 次近距離請求，額外阻擋增加 2 次。兩組無設備時分別有 23 和 30 例本來就沒有提出請求，不能把這些案例算作警示系統的功效。
- **103 筆有事後警示的評分，在請求後首個有警示的樣本都仍有換道請求。** 例如第 308 例在第 1.9 秒才有預測警示，第 2.3 秒淨距降至 1.868 m。第 467 例在 0.8 秒時發出預測警示，到第 2.5 秒淨距剩 1.790 m。這不能推定換道會執行到底或真實駕駛不會接管。

沒有一組通過實車換道驗證。下一步需用不同路段留出資料，核對側方感知時延、切入與退出，在連續車身運動模型中測試能否保留安全退路。不得把試驗警示接上實車訊框。

## 可重播反例

下列編號按資料中的車號、軌跡和方向順序產生，時間均從打燈起算。三個例子中的本車都保持原車道。

- **第 3 例**。假設向右，施力時前方淨距 2.611 m。當下車距到第 0.8 秒才發出警示，延遲版本在 1.1 秒才警示。以過去相對移動預測時，施力當下已有警示。到第 2.5 秒時，兩車已在不同車道上縱向並排。
- **第 20 例**。假設向左，前車在第 0.3 秒進入警示區。施力時淨距 1.663 m，當前警示能擋下請求。加入 0.3 秒延遲後，警示第 0.6 秒才送達，比換道請求晚 0.1 秒，後續仍有 29 個樣本同時存在請求與警示。
- **第 41 例**。假設從第 4 車道向右。施力時第 5 車道的最近淨距為 22.018 m，另有一輛車正從第 6 車道往第 5 車道移動。它的車頭已在本車車頭後方 3.402 m，但只看第 5 車道的預測還沒有納入它。第 1.1 秒車道標記才改為 5，隨後仍有 19 個樣本同時存在請求和警示。第 1.7 秒縱向淨距為 −4.713 m，兩車的車頭中心橫向仍相距約 3.94 m。

第 3、20、41 例在加入橫向預測時，施力當下都有警示且沒有請求。不過**第 16 例**在第 0.5 至 2.5 秒間，對已標記為目標車道的車輛，縱向淨距始終至少 16.136 m，原本四種方法都會提出請求，加入橫向預測後卻被擋下。合成警示沒有包含來源車號，無法據此判定觸發該警示的車是否靠近。這四例均留在報表中。前三個例子的打燈時間對應原檔幀號 223、443、928。

## 資料與重現

U.S. Department of Transportation Federal Highway Administration (2016), *Next Generation Simulation (NGSIM) Vehicle Trajectories and Supporting Data*. [原始資料與授權](https://data.transportation.gov/d/8ect-6jqj)及[US-101 資料字典](https://data.transportation.gov/api/views/8ect-6jqj/files/50459f5f-c40b-4eec-b9a0-72dfef577f15?download=true&filename=US_101_Metadata_Documentation.pdf)。衍生評分依 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 提供。倉庫不包含原始車流紀錄。美國高速道路的歷史車流無法代表當前台灣道路、機車密度或本車盲點設備。

使用[已完成編譯的環境](RESEARCH.md#重新執行)，在儲存庫根目錄執行下列命令。若無法分段讀取，可從官方 US-101 壓縮檔中的 `us-101-vehicle-trajectory-data.zip` 取出同名文字檔，程式會驗證 SHA-256。

```bash
set -e
export OPENBLAS_NUM_THREADS=1
dir=$(mktemp -d)
(
cd "$dir"
curl -fsSL --range 165159985-197698096 --max-filesize 32538112 --output us101_first.deflate 'https://data.transportation.gov/api/views/8ect-6jqj/files/ae894ea3-70b5-400e-b8ed-dc60e1827224?download=true&filename=US-101-LosAngeles-CA.zip'
python3 - <<'PY'
"""Unpack only the selected US-101 trajectory member from a ZIP local record."""
import hashlib
from pathlib import Path
import struct
import zlib

data = Path("us101_first.deflate").read_bytes()
print('compressed local file record SHA256', hashlib.sha256(data).hexdigest())
assert len(data) == 32538112
assert hashlib.sha256(data).hexdigest() == "624343fe0f032ec14c44177730840d4f04dbc75db413c9a45e6b3f512def8e2f"
magic, version, flags, method, time, date, crc, compressed, size, n, extra = struct.unpack_from("<4s5H3I2H", data)
assert magic == b"PK\x03\x04" and flags == 0 and method == 8
assert (crc,compressed,size) == (0xeaacfc15,32538014,167644916)
name = data[30:30+n]
assert name == b"vehicle-trajectory-data/0750am-0805am/trajectories-0750am-0805am.txt"
text = zlib.decompress(data[30+n+extra:], -15)
assert len(text) == size and zlib.crc32(text) == crc
assert hashlib.sha256(text).hexdigest() == "6676066e5b3e7249b7b003a906b28585202623f5d274938b579b4b836f0668c8"
dest = Path(name.decode("ascii")).name
print(dest, 'SHA256', hashlib.sha256(text).hexdigest())
Path(dest).write_bytes(text)
PY
)
file="$dir/trajectories-0750am-0805am.txt"
python -m openpilot.tools.corolla_sil.traffic "$file" --jobs 4 --csv "$dir/traffic.csv"
python -m openpilot.tools.corolla_sil.traffic_intrusion "$file" --jobs 4 --csv "$dir/intrusion.csv"
diff -u docs/altis/research/traffic.csv "$dir/traffic.csv"
diff -u docs/altis/research/intrusion.csv "$dir/intrusion.csv"
python -m unittest openpilot.tools.corolla_sil.{test_ngsim,test_lane_intent,test_lane_change,test_traffic,test_traffic_intrusion,test_traffic_evidence}
```
