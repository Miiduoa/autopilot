# 左箭頭下方顯示的，真是同一個倒數嗎？

[上輪](TURN_DIRECTION.md)讓兩路倒數同時誤讀直行秒數，又把數字位置報到隔壁的左箭頭。**在同張合成圖重讀左箭頭下方的數字，24 組持續錯配全部改為停車交接。** 兩套基準原有的 8 次與 16 次黃燈越線消失，也分別失去 16 次與 4 次抵達。整列數字左右對調時，黃燈越線全部重現。

[桌面重播](../../openpilot/tools/corolla_sil/turn_pairing.py)使用既有 RouteEngine、合成定位、離線路線回覆、固定路口及虛擬運動，未連接 C3X、實車或真實攝影機。以下只衡量這組合成情境的辨識能力與代價。

## 怎麼讀這張圖

- 局部顯示從 0.1 秒起每 0.3 秒擷取，延遲 0.2 秒。每張灰階圖寬 84、高 48 像素。上半保留原來三支方向箭頭，下半在對應欄畫兩位七段數字。近端左轉與直行中心相距 28 像素，兩種定位情境交換排列，第三欄是另一個較遠路口的左箭頭。
- 模擬器按各欄的時相計畫，在擷取時將剩餘秒數往上取整，未亮或歸零就留空。數字由計畫直接畫出，沒有用語意讀值重畫。假設原讀取器即使漏掉整個左轉欄，其原始像素仍可能完整。直行通常比左轉晚 3 秒結束，遠端晚 5 秒。
- 模擬數字垂直振動與回報中心水平誤差各最多 1 像素。固定灰階底紋為 0 至 37，亮段增加 180。以回報中心左右各 6 像素作為十位及個位中心，每段垂直取 3 點，至少 2 點達 128 才算亮。段碼不合法或讀到 00 就視為缺失。缺段也可能讀成別的合法數字，例如 7 變 1。
- 只讀已送達的兩幀，間隔 0.3 秒，最新一幀年齡 0.2 至 0.4 秒。原來的廣播每 0.2 秒取樣、延遲 0.3 秒。沒有將相位切換真值、未來的觀測或事後到達時間送入決策。

保留原本所有路線、燈色、來車、視距、倒數及箭頭否決。兩套基準分開測試，`padding` 在放行時對倒數下界多留 0.7 秒，`settle` 要求廣播截止時間先持續穩定 1 秒。新增的否決只影響停妥後的起步及其後至估計入彎線前 1 m 的複核。

|方法|條件|
|---|---|
|`prior`|上輪 `hold`。放行需兩次左箭頭，放行後若箭頭變暗，最久保留到上一次確認擷取後 0.7 秒。|
|`local`|再要求兩幀分別重讀所報位置的數字，讀值須與該幀回報的秒數相同。|
|`unique`|再檢查左右相隔 28 像素的欄位。每幀都須恰有一個直行箭頭，且其秒數可讀並與本欄不同。|

## 持續錯配和無法辨識的反例

以下每列各 24 組空路。3、4 m/s 各跑 `clean` 和 `later`，停後綠燈長度分別為 2.25、2.50、2.75、3、3.25、6 秒。廣播與局部讀值都誤用直行倒數，局部回報的位置同時錯指左箭頭。每格依序為 **抵達／交接／黃燈越線**。

|基準及數字影像|prior|local|unique|
|---|---:|---:|---:|
|padding 原位 `clear`|16／0／8|0／24／0|0／24／0|
|padding 兩欄都顯示直行 `echo`|16／0／8|16／0／8|0／24／0|
|padding 兩欄數字對調 `cross`|16／0／8|16／0／8|16／0／8|
|settle 原位|4／4／16|0／24／0|0／24／0|
|settle 兩欄都顯示直行|4／4／16|4／4／16|0／24／0|
|settle 兩欄數字對調|4／4／16|4／4／16|4／4／16|

例如 4 m/s、`later`、2.50 秒綠燈的 `settle`。15.9 秒準備放行，收到的數字是 5。原位影像讀到左轉 2、直行 5，當場否決。重影為 5、5，要查鄰欄才會否決。對調為 5、2，兩法都放行。16.75 秒轉黃，17.1 秒才撤銷，17.762 秒越線，最後停在線後 0.88 m。

另有 4 組同樣誤標但位置正確的 2.50 秒綠燈，原箭頭檢查就已全擋。再測 20 組 2.25 秒短綠的 `shared`，左轉廣播與顯示都先沿用 6 秒計畫，轉綠 1.5 秒後才更新。`padding` 的前兩法各有 4 次黃燈越線、16 次交接，`unique` 全交接。此處只是兩欄整秒數恰好相等觸發否決，無從判定舊計畫有誤。`settle` 三法都全交接。

## 誤擋和新增的綠燈越線

正常 80 組為兩速度、兩定位、行進中綠燈及停後 6 秒綠燈，各配空路和 9 個來車時刻。每種組合均保留 8 次抵達、72 次交接。以下另測長綠空路，各列每種方法 4 組，原倒數都正確。每格為 **抵達／交接／撤銷後綠燈越線**。

|條件|prior|local|unique|
|---|---:|---:|---:|
|兩行向合法同秒 `equal`，兩基準各自|4／0／0|4／0／0|0／4／0|
|鄰欄數字遮蔽 `cover`，兩基準各自|4／0／0|4／0／0|0／4／0|
|本欄遮蔽 `blank` 或個位頂段損壞 `broken`，各自|4／0／0|0／4／0|0／4／0|
|padding 本欄數字從第 1.5 秒暗一幀 `early`|4／0／0|1／0／3|1／0／3|
|settle 同上|4／0／0|0／4／0|0／4／0|
|padding 本欄數字從第 2.4 秒暗一幀 `late`|4／0／0|4／0／0|4／0／0|
|settle 同上|4／0／0|1／0／3|1／0／3|
|padding 箭頭從第 1.2 秒暗兩幀 `gap12`|1／0／3|1／0／3|4／0／0|
|settle 箭頭從第 2.1 秒暗兩幀 `gap21`|1／0／3|1／0／3|0／4／0|

時間從轉綠起算。`gap12` 的 `settle` 與 `gap21` 的 `padding` 都是各 4 次抵達。`unique` 要立即看見直行箭頭，因此整排箭頭變暗時可比原保留期限更早撤銷。例如 4 m/s、`later`、`padding` 在 15 秒放行，遇上 `gap12` 時提前至 15.9 秒撤銷，停在線前 0.38 m，17.7 秒再放行並抵達。換成數字暗一幀的 `early`，直到 16.2 秒才撤銷，16.862 秒越線，最後停在線後 0.88 m。**多查一欄能移除一批越線，也引入另一批越線。**

## 分母和限制

[逐次結果](research/turn_pairing.csv)每種組合含 80 組正常、72 組持續錯配、4 組位置正確的誤標、20 組舊計畫、8 組箭頭遮蔽及 24 組其他數字情境，共 208 組。兩套基準、三種方法共 1,248 次重播。[測試](../../openpilot/tools/corolla_sil/test_turn_pairing.py)逐欄比對 416 條基準，對應上輪 272 條不同紀錄。變更影像時重跑的相同行程不能計為獨立樣本。

- `reported/local/peer` 記第一次執行數字檢查時最新一幀的回報、本欄及鄰欄秒數。空白表示沒有檢查或讀不出。`notice_s/notice` 是首次額外否決或暫時保留，可能發生在別幀。`wrong` 是數值不符，`blank` 是本欄缺值，`peer` 是鄰欄不符。
- `release_s` 是最近一次停後放行，可能晚於 `withdraw_s`。`cause` 為撤銷原因，`entry_s/color` 為實際越線時刻與燈色。黃燈固定 2 秒。`margin_m` 為最近一次線前停妥的餘量，`past_m` 為越線後保留原佇列和最後要求至停住的超出距離。
- 10 Hz 虛擬運動保留 0.4 秒佇列與 2 m/s² 的加減速上限。抵達需走完路線且距終點不超過 5 m。停妥等候 6 秒仍無放行則要求交接，不模擬人的反應。只有單一恆速 8 m/s 對向車或空路，沒有測得車身相交。
- 數字圖、箭頭和語意值共用擷取及傳輸。固定欄距、字型、亮度及時相只適用於此合成試驗。沒有測過真實路口、日夜曝光、其他號誌配置、轉彎控制或行人路權，不能據此估計道路風險。

## 重現

從[已編譯的桌面環境](RESEARCH.md#重新執行)根目錄執行。

```bash
(
  set -e
  source .venv/bin/activate
  unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
  out=$(mktemp -d)
  cpu=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
  taskset -c "$cpu" python -m openpilot.tools.corolla_sil.turn_pairing --csv "$out/turn_pairing.csv"
  cmp docs/altis/research/turn_pairing.csv "$out/turn_pairing.csv"
  taskset -c "$cpu" python -m unittest openpilot.tools.corolla_sil.{test_turn_pairing,test_turn_direction,test_turn_agreement,test_turn_remaining,test_turn_commit,test_turn_visibility,test_turn_clearance,test_turn_yellow,test_turn_signal,test_turn_sequence,test_turn_landmark,test_turn_reroute,test_turn_fault,test_junction_nav,test_navigation,test_nav_missed}
  taskset -c "$cpu" ruff check openpilot/tools/corolla_sil/{,test_}turn_pairing.py
  taskset -c "$cpu" ty check openpilot/tools/corolla_sil/{,test_}turn_pairing.py
)
```
