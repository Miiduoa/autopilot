# 左右相機的影像延遲能否從內容辨識

**同一張影像模擬兩個視角，會大幅高估這次檢查的能力。** 在 1,737 個可比較時點，窄角持續落後三幀時，以同源影像測試，原始短窗規則有 1,730 次精確指出落後方向和幀數。改用兩台實際相機拍攝的畫面，只剩 401 次。

將影像按水平帶比較並延長觀察後，另用三段未參與選法的影片測試。持續落後三幀有 354／417 次判對，途中才插入三幀前的畫面，首次判對卻要 **1.1 到 1.6 秒**。兩路一起落後時，這套比較無法指出影像年齡。不能用來允許系統繼續控制車輛。

## 資料與適用範圍

- KITTI Tracking 訓練集 7 段共 2,281 對左右相機畫面，分別為 0015、0019 共 1,435 對，0016、0017 共 354 對，另有 0003、0006、0012 共 492 對。按相同幀號對齊，假設原始資料同步及每秒 10 幀。沒有精確時間戳，本文使用的延遲是人工加入的。
- [資料程式](../../openpilot/tools/corolla_sil/camera_stereo.py)與動態資料讀取程式分別核對校正及定位 ZIP 的版本，影像以鎖定的 ZIP 位元組範圍、SHA-256、逐張 CRC、相機名稱、幀號與尺寸核對。每段生成三個 [ONNX 輸入視角](LANES.md)，依序為左相機窄角、左相機廣角、右相機廣角。七份快取重做並逐位元組比對。原圖與快取均未提交。
- 「同源」使用前兩個視角，「雙相機」用第一與第三個。左窄角取偶數行列，廣角取重建亮度影像中 x 為 128 到 383、y 為 128 到 255 的範圍，兩者各 128 × 256。相同內參方向的投影仍有雙目視差，且原始鏡頭沒有 C3X 的真實視野。影片來自德國，資料不代表台灣道路、車主的相機安裝或硬體負荷。
- 下文只用於桌面故障研究，無車道真值、車輛回授或煞車介入，不能產生碰撞率或誤煞率。[配對及監督測試](TIMING.md)、[局部遮擋](TILES.md)各自獨立。短暫舊畫面直接替換模型輸入，沒有假定它會通過實機的配對或監督。

## 短暫舊畫面和持續落後

[內容檢查程式](../../openpilot/tools/corolla_sil/camera_lag.py)只讀當下和過去的像素。窄角落後為正，廣角落後為負。以 `delay3` 為例，假設原時序按幀號進行，有兩種不同問題。

1. 在第 t 幀起的 5 個時點，將窄角換成第 t−3 到 t+1 幀，隨後切回 t+5。開始時向後跳，結束時向前跳。前 3 幀已經在故障前送過，後 2 幀尚未看過。
2. 從起始時就落後 3 幀，兩路都持續順序更新。此時窄角不會重複已送過的畫面，與第一種的偵測難度不同。

[短暫結果](research/camera_bursts.csv)每個位置暖機 20 幀，記錄 5 幀干預與 10 幀恢復，各字元或數字代表一幀。10 個原始片段和 6 個追加近停片段的時間見[遮擋測試](TILES.md)與[中斷測試](DROPOUT.md)。若任一視角與前 4 幀之一的每個亮度樣點相差至多 2，記下相隔幀數，另比較警示維持到其後 2 幀。這個維持時間與 5 幀注入長度恰好吻合。

|前 10 段，各 50 個干預幀|直接發現重複|含其後兩幀|
|---|---:|---:|
|沒有故障|0|0|
|窄角、廣角或兩者落後三幀，逐條件計|30|50|
|窄角落後三幀加 ±2 亮度雜訊|30|50|
|窄角落後三幀加 ±4 亮度雜訊|0|0|
|窄角落後一幀|10|30|

同源和雙相機在這項重複檢查上計數一致。6 段追加近停影片中，三幀前的舊圖直接辨識 18／30，延長後 30／30。這些條件的恢復期都沒有留下重複警示。若兩路從開始就持續落後、沒有跳回已經播過的畫面，重複檢查在全部測試裡都沒有發出警示，不能把 50／50 推廣成持續延遲偵測率。

## 比較兩路影像的變化

每個時點先對相鄰亮度取絕對差，再依區域求平均。取最近 6 個差分，對各區扣除自身時間平均，再將所有值合起來計算兩路的正規化內積。比較同步與前後各 1 到 4 幀，僅使用已到達的歷史。最高相關值至少 0.60、相較零延遲至少高 0.15 且落後量非零才警示。訊號無變化時不警示。沒有警示可能代表沒有足夠證據。

[短窗完整結果](research/camera_lag.csv)四段影片先捨棄 3 幀，保留 6 個差分與最多 4 幀的位移歷史，從第 13 幀開始計分，首幀編號為 0。合計 1,737 個時點，按當下速度估計低於 0.1 m/s 分組，近停有 733 個。原始雙相機無干預仍有 448 個警示，其中 314 個在近停組。窄角落後三幀時有 733 個警示，其中 401 個方向和幀數皆正確，近停組僅判對 36 個。短暫故障只有 5 幀，填不滿 6 個差分，故障切回正常的差分也會留在觀察窗內。

[四種方法](../../openpilot/tools/corolla_sil/camera_consensus.py)依相同比較起點測試。短窗分 8 × 8 區。投票要求最近 12 次短窗至少 8 次指向同一個非零落後量。長窗改為 18 個差分。水平帶也取 18 個差分，但用 16 個橫跨整個重疊區的帶狀區域，減少左右視差讓物體落入不同區域的影響。各方法從第 25 幀開始，計分範圍一致。以下的判對次數均要求方向與幀數完全相同，分母含未發警示。

|[四段比較](research/camera_consensus.csv)，各 1,689 時點|正常誤報|窄角落後一幀判對|窄角落後三幀判對|廣角落後三幀判對|
|---|---:|---:|---:|---:|
|短窗|439|296|385|400|
|投票|281|183|258|246|
|長窗|553|219|422|409|
|水平帶|94|662|1,259|1,332|

在原來四段挑出水平帶法之後固定設定。依錄製車速度選取未參與這次挑選的 0003、0006、0012，涵蓋行駛、停走和近停。此處為同資料集額外驗證，未證明跨地區、跨設備泛化。

|[追加三段](research/camera_check.csv)，各 417 時點|正常誤報|窄角落後一幀判對|窄角落後三幀判對|廣角落後三幀判對|
|---|---:|---:|---:|---:|
|短窗|119|83|118|118|
|投票|49|61|92|90|
|長窗|94|58|131|127|
|水平帶|0|263|354|347|

追加資料中，水平帶法對窄角持續落後三幀發出 395 次警示，354 次判對，41 次錯估方向或幀數，22 次無警示。兩路一起落後三幀時，兩者仍相對同步，417 個時點都未警示。這是相對時間檢查的限制。正常誤報為零只適用於這 417 個時點。相鄰視窗高度重疊，計數不能當作獨立場景次數。

### 途中才開始落後

[轉換過程](research/camera_transition.csv)在第 0003 段第 30 幀、0006 第 30、115、200 幀和 0012 第 30 幀開始，各設 25 幀故障，再觀察 22 幀恢復。先用 25 幀正常輸入暖機。每個位置的各方法輸入一致。表中「首次」為相對故障開始的時間，粗估每幀間隔 0.1 秒。

|水平帶法|干預期發出警示／125|判對／125|至少曾判對的片段／5|首次判對秒數|恢復後仍警示／110|
|---|---:|---:|---:|---|---:|
|窄角落後一幀|23|20|2|1.2、1.8|27|
|窄角落後三幀|64|54|5|1.2、1.4、1.6、1.1、1.1|31|
|廣角落後三幀|49|47|5|1.2、1.5、1.5、1.1、1.2|24|

例如在 0003 第 30 幀，車速約 39.2 km/h。窄角落後 3 幀，首次判對約 1.2 秒。若假設等速，這段時間已行駛約 13 m，未計算煞車距離。0006 第 30 幀的廣角落後測試只在 25 幀中判對 1 幀。水平帶法偏慢，保留作事後診斷。不可讓駕駛提示或降級等待它判定。

## 實際模型推論

[ONNX 反應](research/camera_inference.csv)使用本分支鎖定的模型，把左相機窄角與右相機廣角送入模型。10 個原有片段，各用 20 個來源幀作共同歷史。後續每個分支有 5 幀介入與 5 幀恢復。原始約 10 Hz，每個來源幀重複兩次。共 1,400 次推論，去掉共用歷史後留下 1,000 列。重跑結果逐位元組相同，每個來源幀的兩列除模型週期外在 CSV 精度下一致。此處每對只計一次。

和前輪同源無故障對照比較，100 個來源時點雙線是否同時達到 0.5 的判斷均一致，車道中心差最大 0.0862 m。以下改用同一時刻未干預的雙相機模型估計作參考，量測鏡頭前方 20 m 的估計中點。

|輸入|故障期雙線達標／50|恢復期雙線達標／50|故障期最大絕對差 m|恢復期最大絕對差 m|
|---|---:|---:|---:|---:|
|雙相機原始|5|5|0|0|
|窄角換三幀前影像|7|3|0.422|0.438|
|廣角換三幀前影像|5|5|0.057|0.037|
|兩路都換三幀前影像|7|3|0.475|0.474|
|窄角下半部全黑|1|5|0.788|0.460|

窄角或兩路變舊都在 0019 第 155、156 幀出現干預後才達標，並在恢復後的 0015 第 35、36 幀失去原本達標的判斷。下半部全黑使 0015 第 30 到 34 幀全數不達標，0019 第 156 幀反而達標。只有部分遮擋造成至少 0.5 m 的差異，共 4 幀，兩組信心都未達門檻。模型輸出差異不能換算成偏離車道或碰撞。

## 重現與授權

從儲存庫根目錄使用 Bash，先依[車道實驗](LANES.md#重現與授權)建立 `out`、`cpu` 和 `model`。只需環境與模型，無需下載 Road 資料。建議使用新目錄，保留超過 6 GB 空間。兩個影像 ZIP 只下載指定段落，伺服器需支援 Range。已有的完整同版 ZIP 也可按相同位元組起訖取樣。雜湊不同就停止，應先核對資料與軟體版本。下列 32 項測試涵蓋雙相機資料、模型輸入、時間順序、案例與報表，另有[分區測試 12 項](TILES.md#重現與授權)。

```bash
set -e
export OPENCV_FOR_THREADS_NUM=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pairs="$out/paired"
mkdir -p "$pairs"
base=https://s3.eu-central-1.amazonaws.com/avg-kitti
for name in calib oxts; do
  curl -fsSL "$base/data_tracking_$name.zip" -o "$out/data_tracking_$name.zip"
done
"$cpu" - "$out" "$base" <<'PY'
import subprocess
from pathlib import Path
import sys
from openpilot.tools.corolla_sil.camera_stereo import LEFT, RIGHT
from openpilot.tools.corolla_sil.pedestrian_eval import verified
for k, left in LEFT.items():
  for cam, ext, (start, end, sha) in [(2, "part", (left.start, left.end, left.digest)), (3, "right", RIGHT[k])]:
    dest = Path(sys.argv[1]) / f"{k:04d}.{ext}"
    if not dest.exists():
      with dest.open("xb") as stream:
        for lo in range(start, end + 1, 16000000):
          hi = min(end, lo + 15999999)
          url = f"{sys.argv[2]}/data_tracking_image_{cam}.zip"
          data = subprocess.check_output(["curl", "-fsSL", "--max-filesize", "16000000", "--range", f"{lo}-{hi}", url])
          if len(data) != hi - lo + 1:
            raise ValueError("Incorrect range")
          stream.write(data)
    verified(dest, sha)
PY
"$cpu" -m openpilot.tools.corolla_sil.camera_stereo "$out/data_tracking_calib.zip" --parts "$out" --out "$pairs"
"$cpu" -m openpilot.tools.corolla_sil.camera_lag "$out" --cache "$pairs" --out "$out"
"$cpu" -m openpilot.tools.corolla_sil.camera_consensus "$out" --cache "$pairs" --csv "$out/camera_consensus.csv"
"$cpu" -m openpilot.tools.corolla_sil.camera_check "$out" --cache "$pairs" --out "$out"
"$cpu" -m openpilot.tools.corolla_sil.camera_inference "$pairs" "$model" --csv "$out/camera_inference.csv"
for name in bursts lag consensus check transition inference; do
  diff -q "$out/camera_$name.csv" "docs/altis/research/camera_$name.csv"
done
"$cpu" -m unittest openpilot.tools.corolla_sil.{test_camera_stereo,test_camera_inference_evidence,test_camera_lag,test_camera_lag_evidence,test_camera_consensus}
```

影像來自 [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)，引用 Geiger、Lenz、Urtasun，*Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*，CVPR 2012。衍生評估資料依 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 限非商業研究使用。未提交來源影像、定位、模型權重或推論快取。
