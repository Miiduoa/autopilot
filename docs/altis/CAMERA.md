# 移動影像辨識、停讓與重新起步

**「有人時畫面都有警示」不足以確認能煞停。** 在這兩段影片中，Faster R-CNN 搭配提前預測與 0.3 秒警示保留，全部 508 個佔用幀都有警示。逐人檢查時，僅 335 幀直接警示到範圍內的每一個人。虛擬車仍有接觸行人的反例。這項研究不接入 C3X 或任何實車控制。

## 相同畫面、不同偵測來源

從 [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) 訓練集取 0015、0019 **完整序列**，分別 376、1,059 幀。實際解碼 1,435 張原始影像，對每張執行兩套 TorchVision 模型。這兩段已用於前輪分析，並非獨立的新驗收集。沿用[移動鏡頭實驗](MOVING.md)的 10 Hz 假設、姿態、位置積分、估距和評分定義。此處 Regionlets 所有表格只統計這兩段，不能直接與前輪合計 21 段的表格比較。

- `square` 使用 SSDLite320 MobileNetV3 Large，每張切成 5 個橫向重疊正方形，去除人工裁切邊界的碎框並合併結果。`faster` 使用 Faster R-CNN MobileNetV3 Large FPN 全圖推論。兩者使用 COCO 預訓練權重，分數至少 0.25 的行人候選才進快取。兩段分別得到 SSDLite 468、6,100 個候選，Faster R-CNN 1,211、13,011 個候選。0019 與[前次抽樣](RANGE.md)重合的 32 個畫面，分別有 187、406 個候選，其框座標、順序與分數逐項相同。
- 兩模型均採 [guarded 追蹤](../../openpilot/tools/corolla_sil/video_tracker.py)。0.50 以上可建立新軌跡，較弱的框只能在既有追蹤符合額外條件時接續，漏檢時不填入虛構位置。`regionlets` 是 KITTI 發布的候選，保留前輪原分數門檻 1 和相鄰畫面貪婪配對。差異包含偵測器、門檻和追蹤器，無法歸因於單一模型。
- 兩段共有 6,840 筆行人框。攝影機前方 20 公尺、左右各 1.20 公尺內共 880 個行人觀測，集中在 508 幀和 14 段連續事件，其中 361 幀攝影車速達 0.5 m/s。其餘 927 幀用來統計額外警示。範圍外可能仍有真實危險。

|來源|追蹤後輸出框|拍攝時配對／6,840|同步漏警示幀／508|延遲未補償漏警示幀|補償與橫移聯集漏警示幀|
|---|---:|---:|---:|---:|---:|
|Regionlets|7,386|5,175|8|22|9|
|SSDLite|4,450|3,222|147|165|153|
|Faster R-CNN|8,320|4,213|18|34|18|

延遲組使用兩幀前的資料，名義 150 ms 經 10 Hz 取樣後相差 200 ms。這是控制實驗假設，沒有測得 C3X 的運算時間。拍攝時按 IoU 至少 0.50 一對一核對身分，評分時仍須對到同一人。補償與橫移聯集為 `either`，在 20 公尺內使用車身位移補償或補上行人橫移後的位置。

將範圍延伸至 35 公尺，另預測 1.5 秒橫向移動的 `cross` 結果如下。直接警示只計當幀新收到的觀測。若只有未配對的框或其他人觸發新警示，也算當幀未對到範圍內的任何人。保留警示只改變整幀有無警示，不補算個別行人。

|來源|直接警示涵蓋人次／880|直接涵蓋所有人幀／508|有新警示但未對到範圍內任何人幀|漏警示幀，保留前 → 後|額外警示幀，保留前 → 後|
|---|---:|---:|---:|---:|---:|
|Regionlets|729|387|7|2 → 0|362 → 498|
|SSDLite|495|212|44|111 → 72|119 → 195|
|Faster R-CNN|669|335|36|4 → 0|329 → 467|

保留 3 幀後，SSDLite 仍漏掉 72 幀，全部發生在攝影車速至少 0.5 m/s 時。0019 第 146 至 248 幀的事件中，共漏掉 29 幀，開頭連續 22 幀沒有警示。Faster R-CNN 有 4 幀僅依靠延長的警示覆蓋。若一律用額外警示較少的結果，會忽略漏檢風險。

## 模擬與對照方式

沿用[同一組 6 個片段和兩種車輛模型](MOVING.md#把警示送入縱向模擬)。0015 三段互相重疊，六段不能當作六個獨立路口。每一列的 12 個條件為相同 6 個片段 × 一般車及慢反應車。縱向規劃、控制、Toyota CAN 和 panda 安全檢查沿用原測試架構。影像、偵測和行人路徑不因煞車改變。沒有實際 PCS、加裝全速域 ACC、轉向或後車追撞模型。

1. `cross` 先依錄影車的視角挑選可能穿越者，再用虛擬車距離求最近停讓界線。後續比較均保留 3 幀。沒有新候選時，保留上一次的整組界線。只要有新候選就替換舊組。
2. `recenter` 用每個框的拍攝時刻位姿，把三維位置轉到片段起點座標。最近連續 3 至 6 次觀測在世界座標估速，投影到起點橫軸後限制為 ±2.5 m/s，從拍攝位置掃至 1.7 秒後。每 100 ms 以模擬器提供的當下位移，檢查虛擬相機正前方 35 公尺內、與固定直線範圍相交的目標。保留與替換規則不變。
3. `combine` 沿用重新定位，但合併最近 4 個接收時刻的候選。若新畫面只剩下遠處的行人，近處的界線仍可保留最多 0.3 秒。界線是起點座標中的固定位置，沒有跟著車子往前移。
4. 看到重啟反例之後，追加 `restart`。以 `recenter` 為基準，當相鄰 100 ms 的模擬前進距離完全相同且仍有可用界線，保留上限由 3 幀改成 12 幀，從原始接收時刻起算。新的一組仍會替換舊組，已經過期的界線不會重新出現。報表中這組 `hold=12` 代表停住時的上限。這項假設仰賴虛擬車精確位移，沒有驗證輪速量化、溜車、坡度和加裝模組的停車保持。

每 50 ms 選擇仍在車前最近的可用停讓界線。其位置等於目標深度減去車頭偏移 1.50 公尺和行人半長 0.30 公尺。後續合成模型另留 3 公尺煞停餘裕。追蹤可用片段開始前歷史，但不得把開始前拍下的框用作警示。每場實驗從相同初速開始，巡航最低設定 30 km/h，會使部分慢速片段加速。

`first_change_s` 為新方法和原本警示在**同一條新軌跡**上第一次選到不同可用界線的時間。橫向位置、縱向差距和朝向取最近一次 10 Hz 接收時刻，可能比差異時間早 50 ms。後續差異量仍使用新軌跡，不能解讀為兩輛車各自行駛後的直接對照。未出現差異的案例另核對軌跡與接觸結果。

## 結果與反例

下表以積分位置重建行人路徑，另以 GPS 位置對同一條模擬車軌跡重評。兩者共用同一套 OXTS 感測器。接觸數包含車輛停住時的幾何重疊，速度是首次接觸時的自車時速。停到結束要求沒有接觸且片尾 0.5 秒完全靜止。重啟次數只統計起步瞬間前 20 公尺內仍有標註行人者。

|來源|方法|接觸／12|GPS 重評接觸／12|最高接觸 km/h|停到結束|有人時重啟|
|---|---|---:|---:|---:|---:|---:|
|Regionlets|cross|5|6|8.92|3|1|
|Regionlets|recenter|6|7|12.19|3|0|
|Regionlets|combine|6|7|11.00|5|0|
|Regionlets|restart|5|6|8.17|4|0|
|SSDLite|cross|8|6|37.76|4|2|
|SSDLite|recenter|8|6|37.76|3|1|
|SSDLite|combine|8|6|37.76|3|1|
|SSDLite|restart|8|6|37.76|3|0|
|Faster R-CNN|cross|7|6|21.24|3|0|
|Faster R-CNN|recenter|6|6|21.24|3|0|
|Faster R-CNN|combine|6|6|21.24|5|0|
|Faster R-CNN|restart|7|4|21.24|3|0|
|直接提供拍攝時身分和三維標註|四法各自的結果|6|6|20.97|4|0|

即使直接使用標註，仍有 6／12 個條件接觸行人。此對照只用來查找感知後的限制。沒有與 Tesla 同條件實測，也沒有測試實車的緊急制動。

### 同一個重啟時間差，結果相反

0019 第 900 幀開始，比較 `recenter` 和 `restart`。下列時間由片段起點起算。

- Regionlets 一般車原本 10.15 秒重啟，13.38 秒以 12.19 km/h 側面接觸 83 號行人。延至 11.05 秒重啟後沒有接觸，但片尾又停了下來。
- Faster R-CNN 一般車原本 9.64 秒重啟，沒有接觸。延至 10.54 秒重啟後，在 13.70 秒以 0.58 km/h 正面接觸 83 號行人。原先沒有接觸的軌跡與攝影車縱向偏離最高 22.75 公尺。改用 GPS 位置評分時，兩者接觸與否正好相反。
- 同一模型的慢反應車從 9.92 延到 10.82 秒重啟。接觸時的自車速度由 3.49 降到 0 km/h，車身仍與 83 號行人軌跡重疊。換用 GPS 位置時判為沒有接觸。無法僅依模擬判定真實行人會如何避讓。
- SSDLite 另在 0019 第 580 幀起的一般車原有一次前方有人時重啟，多等後整段沒有重啟。沒有證據表示車已安全通過。

### 何時警示到真正接觸的行人

[逐案核對](research/moving_attribution.csv)涵蓋三種來源，每種比較 `either` 不延長及 `cross` 多留 3 幀。先從重播表取出第一個接觸對象，再回查拍攝時框的配對。只考慮片段開始後拍攝、接觸或片尾之前已送達的觀測。沒有接觸時保留空白人別欄位，同時接觸多人則每人各列一筆。配對或警示時刻都已包含 200 ms 延遲。接觸時仍在候選清單不保證界線在車前，也不能證明控制器採用了這個目標。

|來源|方法|接觸|已配對|曾列入候選|首批警示含該人|接觸時仍在候選|
|---|---|---:|---:|---:|---:|---:|
|Regionlets|either|6|6|4|2|4|
|Regionlets|cross|5|5|5|2|4|
|SSDLite|either|9|9|7|6|5|
|SSDLite|cross|8|8|8|6|6|
|Faster R-CNN|either|6|6|4|2|3|
|Faster R-CNN|cross|7|7|7|2|6|

0015 第 50 幀起的一般車，Regionlets 的 `either` 第 0.4 秒就收到與 10 號行人配對的框，直到第 8.8 秒才將他列為候選，距接觸只剩 0.248 秒。Faster R-CNN 同段先接觸的是 11 號行人，第 0.6 秒已有配對，第 9.0 秒才觸發，僅餘 0.155 秒。SSDLite 的 `cross` 在第 30 幀起的慢反應車，直到 3.6 秒才收到與 5 號行人配對的框，當下立即列入候選，但只剩 0.477 秒就以 37.76 km/h 接觸。三例反映需要分開處理的辨識延遲與判斷延遲。

### 重煞與誤煞

重用前輪按 Regionlets 警示次數挑出的 [8 個減速對照片段](research/moving_selection.csv)。每方法有 16 個條件，均沒有完全停車。峰值減速度達 2 m/s² 者，`cross` 3 次、`recenter` 4 次、`combine` 6 次、`restart` 4 次。0002 第 63 幀起，換成 `recenter` 後一般車峰值由 1.35 增到 2.17 m/s²，慢反應車由 1.00 增到 2.28 m/s²。前輪發現部分片段 20 至 35 公尺間仍有物體，這些重煞無法直接定性為誤煞。對照組沒有 SSDLite 或 Faster R-CNN 的完整影像，不能以此比較三種偵測器的誤煞率。

### 場次與下一步

固定錄影視角的 SSDLite 一般、延伸方法分別執行 62 和 36 次，Faster R-CNN 分別 66 和 34 次。同一片段、車輛模型與輸入完全相同時共用運算，198 次共產生 216 列比較。另有虛擬位置回授與合併候選 128 次、停車後延長 64 次。合計 **390 次行人縱向模擬**。表內每個 `run` 編號只在該檔有效。先前 Regionlets 與標註的固定視角成績只供對照。本輪另重跑兩個上一輪反例逐欄相符，未重複計入。以上不包含[裁切號誌實驗](LIGHTS.md)。

下一步要把逐人候選追到每一個 20 Hz 週期真正採用的界線，量出錯誤估距、目標轉換、警示過期和重啟的影響。仍缺隨虛擬車改變的影像、未見過的台灣路段、C3X 鏡頭和延遲、Altis 實際制動回授及加裝模組的獨立驗證。

## 報表索引

|來源|一般方法|延伸預測|虛擬車位置回授|停車後延長等待|
|---|---|---|---|---|
|Regionlets、標註|[上一輪](research/moving_public_replay.csv)|[上一輪](research/early_public_replay.csv)|[重播](research/virtual_public.csv)|[重播](research/restart_public.csv)|
|減速對照|[上一輪](research/moving_controls.csv)|同左|[重播](research/virtual_controls.csv)|[重播](research/restart_controls.csv)|
|SSDLite|[逐人](research/moving_square_counts.csv) · [策略](research/moving_square_policies.csv) · [事件](research/moving_square_events.csv) · [重播](research/moving_square_replay.csv)|[逐人](research/early_square_counts.csv) · [策略](research/early_square_policies.csv) · [事件](research/early_square_events.csv) · [重播](research/early_square_replay.csv)|[重播](research/virtual_square.csv)|[重播](research/restart_square.csv)|
|Faster R-CNN|[逐人](research/moving_faster_counts.csv) · [策略](research/moving_faster_policies.csv) · [事件](research/moving_faster_events.csv) · [重播](research/moving_faster_replay.csv)|[逐人](research/early_faster_counts.csv) · [策略](research/early_faster_policies.csv) · [事件](research/early_faster_events.csv) · [重播](research/early_faster_replay.csv)|[重播](research/virtual_faster.csv)|[重播](research/restart_faster.csv)|

## 重現與授權

先準備[已編譯的主環境](RESEARCH.md#重新執行)、[獨立 TorchVision CPU 環境和 SSDLite 權重](RESEARCH.md#獨立影像測試環境)。本輪影像環境使用 Python 3.12、PyTorch 2.8.0+cpu、TorchVision 0.23.0+cpu、NumPy 2.5.5、Pillow 13.0.0。從儲存庫根目錄執行。若主機不支援 Range，需先下載完整壓縮檔並依同一組首尾位元組擷取。本輪 Faster R-CNN 平行分批執行，以下直接逐段推論，使用相同模型及保留門檻。勿和前輪稀疏抽樣共用輸出目錄。

```bash
(
  set -e
  unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
  export OPENBLAS_NUM_THREADS=1
  dir=$(mktemp -d)
  echo "$dir"
  base=https://s3.eu-central-1.amazonaws.com/avg-kitti
  for name in label_2 calib det_2_regionlets oxts; do
    curl -fsSL "$base/data_tracking_$name.zip" -o "$dir/data_tracking_$name.zip"
  done
  python - "$dir" "$base/data_tracking_image_2.zip" <<'PY'
from pathlib import Path
import subprocess
import sys
from openpilot.tools.corolla_sil.kitti_moving import SAMPLES
for key, part in SAMPLES.items():
  with (Path(sys.argv[1]) / f"{key:04d}.part").open("wb") as out:
    for lo in range(part.start, part.end + 1, 16000000):
      hi = min(lo + 15999999, part.end)
      data = subprocess.check_output(["curl", "-fsSL", "--max-filesize", "16000000", "--range", f"{lo}-{hi}", sys.argv[2]])
      if len(data) != hi - lo + 1:
        raise ValueError("Incorrect range")
      out.write(data)
PY
  curl -fsSL https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth -o "$dir/frcnn.pth"
  /tmp/ped-eval/bin/python -m openpilot.tools.corolla_sil.kitti_moving "$dir" /tmp/ssdlite.pth --out "$dir/cache" --square
  /tmp/ped-eval/bin/python -m openpilot.tools.corolla_sil.kitti_moving "$dir" "$dir/frcnn.pth" --out "$dir/cache" --faster
  root=docs/altis/research
  cp "$root"/{moving,early}_public_replay.csv "$dir/"
  for src in square faster; do
    args=("$dir" --source "$src" --cache "$dir/cache")
    python -m openpilot.tools.corolla_sil.moving_eval "${args[@]}" --out "$dir"
    python -m openpilot.tools.corolla_sil.moving_eval "${args[@]}" --out "$dir" --anticipate
    python -m openpilot.tools.corolla_sil.moving_replay "${args[@]}" --csv "$dir/moving_${src}_replay.csv"
    python -m openpilot.tools.corolla_sil.moving_replay "${args[@]}" --csv "$dir/early_${src}_replay.csv" --anticipate
  done
  python -m openpilot.tools.corolla_sil.moving_attribution "$dir" --cache "$dir/cache" --reports "$dir" --csv "$dir/moving_attribution.csv"
  for src in public controls square faster; do
    args=("$dir" --source "$src" --cache "$dir/cache")
    if [[ "$src" == controls ]]; then args=("$dir" --selection "$root/moving_selection.csv"); fi
    python -m openpilot.tools.corolla_sil.moving_virtual "${args[@]}" --csv "$dir/virtual_$src.csv"
    python -m openpilot.tools.corolla_sil.moving_virtual "${args[@]}" --csv "$dir/restart_$src.csv" --restart
  done
  for f in "$dir"/{moving,early}_{square,faster}_*.csv "$dir"/moving_attribution.csv "$dir"/{virtual,restart}_*.csv; do
    diff -q "$root/$(basename "$f")" "$f"
  done
  python -m unittest openpilot.tools.corolla_sil.{test_moving_gate,test_moving_virtual_evidence,test_moving_attribution,test_moving_camera_evidence}
)
```

感謝 Geiger、Lenz、Urtasun 等人提供 KITTI 資料，引用 *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*，CVPR 2012。KITTI 衍生評估資料依 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 提供，限非商業研究。儲存庫未收錄原始影像、定位、標註、權重或候選框快取。
