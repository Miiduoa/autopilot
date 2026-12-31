# 行人追蹤結果晚到，接觸風險怎麼變

**額外延遲 0.3 秒，三種偵測輸入合計 36 個條件中，兩組原本無接觸的案例新增接觸。** 同時有四組原先接觸的案例變為無接觸。以速度積分重建行人位置，接觸總數從 20 降至 18。改用 GPS 位置重評同一批虛擬車軌跡，從 16 增至 23。資料不足以認定哪種位置估計較準確，不能把接觸數下降當作延遲有益。

此處只測額外送達延遲的敏感度。沒有用雙鏡頭延遲分數作為煞車輸入，亦未加入自動緊急煞車。實車感知、PCS 與加裝的全速域 ACC 仍須獨立驗證。

## 測試條件

[實驗程式](../../openpilot/tools/corolla_sil/camera_pedestrian.py)沿用[移動鏡頭縱向模擬](CAMERA.md)的 `restart`。行人攝影機觀察、追蹤、橫向預測和投影都不變。在投影後將整筆候選深度延後 0、1、3 個來源幀，在開頭補空集合，超過片尾的候選不再送達。同步移動僅供診斷的參考時程。未移動接觸計分時鐘、標註、攝影車姿態或其他用路人。未按新增延遲重新外推行人速度。

原本已有 150 ms 延遲假設。在 10 Hz 接收時鐘上向上取整為 2 幀，因此本表比較的送達時間為拍攝後 2、3、5 幀。相對於原始設定，分別增加 0、100、300 ms。保留同一個 35 m 距離檢查、一般 3 幀保留與停住時 12 幀延長條件。執行 Toyota 縱向規劃、控制、虛擬 CAN、panda 安全檢查和車輛模型。車速和位置有回授，錄影和行人不會因虛擬車改變動作。

[逐次結果](research/camera_pedestrian.csv)包含 192 次重播。六個接近行人片段使用 0015、0019，0015 的三個片段互相重疊。每種輸入搭配一般和慢反應兩種虛擬車，共 12 個條件。獨立列出直接使用標註位置的參考，另外八段減速對照只用 Regionlets。各列使用的片段重疊，不能當成獨立路測里程。

## 量測與反例

接觸以虛擬車與重建的行人軌跡首次幾何交疊為準，包含自車已停下的情況。速度為首次交疊時的自車速度。GPS 評分與速度積分使用同一套 OXTS，兩者不構成兩份獨立真值。

|每種輸入 12 組，計接觸數|原設定|多 0.1 秒|多 0.3 秒|
|---|---:|---:|---:|
|Regionlets|5|7|6|
|SSDLite 分窗|8|7|7|
|Faster R-CNN|7|7|5|
|直接採用標註位置，另計|6|6|7|

|三種偵測輸入，每欄 36 組|原設定|多 0.1 秒|多 0.3 秒|
|---|---:|---:|---:|
|速度積分下接觸|20|21|18|
|其中接觸時仍在移動|19|21|17|
|GPS 重評接觸|16|19|23|
|無接觸且最後 0.5 秒完全靜止|10|9|9|
|相對原設定新增接觸|—|2|2|
|原本接觸，重播未接觸|—|1|4|
|首次接觸改為不同人|—|3|4|
|同一人首次接觸時速度升高／降低|—|13／3|10／2|

- 0015 第 30 幀起，一般車直接用標註位置，三組均與第 8 號行人側面交疊。首次速度為 2.25、4.71、6.94 km/h。即使提供行人位置，也未能保證煞停。
- 同一片段的慢反應車使用 Regionlets。原設定沒有接觸，增加 0.1 秒後以 21.24 km/h 正面接觸第 5 號行人，再增加到 0.3 秒則未接觸。GPS 重評對這三組恰好給出相反判斷。
- 0019 第 900 幀起，一般車使用 Regionlets，原設定停在片尾。額外延遲 0.1 和 0.3 秒分別以 3.07 和 10.17 km/h 側面接觸第 86 號行人。
- 0019 第 580 幀起，一般車使用 SSDLite 分窗。增加 0.3 秒新增一次第 56 號行人側面交疊，當時自車速度為零。不能把所有交疊都稱為移動中撞擊。


### 為什麼資料晚到反而提早選定停讓位置

在 0015 第 30 幀起的 Regionlets 重播，兩種車輛模型都出現同一現象。[距離檢查](../../openpilot/tools/corolla_sil/moving_gate.py)在收到新結果時只做一次。當時超過 35 m 的候選會被捨棄，之後即使車輛接近也不重新評估那一筆。

|額外延遲|同一筆候選的送達秒數|距虛擬相機 m|當下納入候選|全段首次選定停讓位置的秒數|
|---|---:|---:|---|---:|
|0|0.30|36.63|否|1.90|
|0.1 秒|0.40|35.56|否|2.00|
|0.3 秒|0.60|33.43|是|0.60|

該筆候選在片段起點座標系的深度固定為 39.83 m。前兩組直到另一筆估計在 35 m 內才選到停讓位置。第三組雖然先選到位置，一般車首次接觸從第 8 號行人改為第 7 號，速度由 8.17 升至 9.64 km/h。表中時間為規劃輸入的 `wait_s`，不等於開始減速或實際煞車的時間。

### 減速對照及通訊檢查

八段對照各用兩種車輛模型。三種延遲下皆無接觸，也沒有在最後 0.5 秒持續靜止。車速高於 0.3 m/s 時，最大減速度至少 2 m/s² 的組數為 **4、6、6**。增加延遲後，0013 第 6 幀起的一般車和 0019 第 810 幀起的慢反應車均新跨過這個門檻。這些片段按既有警示選出，無完整的應煞與不應煞標註，不能換算成誤煞率。

下一步在同一批輸入比較有期限的重新評估，記錄舊候選是否取代較新的行人位置、處理多人時是否遺漏近處目標，以及對照組是否增加不必要的減速。另需取得獨立道路資料和車主加裝模組的延遲、低速與退出量測。以上結果沒有證明實車能辨識、避讓或保護行人。

### 逐幀核對

加入 CAN 檢查後完整重跑 192 組，所有原有欄位逐列一致。另核對未加延遲的 64 組，除了實驗名稱、序號及新增監測欄位，其餘均與既有 `restart` 結果相同。100 Hz 虛擬 CAN 在每組第 0 幀都回報無效，第 51 幀才接合巡航，從接合起至片尾沒有一幀無效。程式會在這段期間任何一幀無效時停止測試。初始警告不隱藏，也不能用這項檢查推論實車 CAN 可靠度。

## 重現與授權

使用[移動鏡頭實驗](CAMERA.md#重現與授權)的主開發環境與資料。讓 `dir` 指向相同資料目錄，包含 KITTI 標註、校正、定位、Regionlets 和 `cache` 下兩段影片的完整 square 與 faster 快取。從儲存庫根目錄執行，以下包含 5 項回歸檢查。

```bash
(
  set -e
  unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  root=docs/altis/research
  python -m openpilot.tools.corolla_sil.camera_pedestrian "$dir" --cache "$dir/cache" --jobs 4 \
    --selection "$root/moving_selection.csv" --csv "$dir/camera_pedestrian.csv"
  diff -q "$dir/camera_pedestrian.csv" "$root/camera_pedestrian.csv"
  python -m unittest openpilot.tools.corolla_sil.test_camera_pedestrian
)
```

下列片段另重播前述 35 m 篩選案例，列出車輛模型、額外延遲幀數、深度、相對距離、當下停讓位置及首次選定時間。

```bash
python - "$dir" <<'PY'
from pathlib import Path
import sys
from openpilot.tools.corolla_sil import moving_replay, moving_virtual, camera_pedestrian

for scene, plan, plant, names in moving_virtual.cases(Path(sys.argv[1]), None, "public", None, restart=True):
  if (names[0][0], scene.key, scene.start) != ("regionlets", 15, 30):
    continue
  for steps in camera_pedestrian.ADDED_FRAMES:
    shifted = camera_pedestrian.delayed(plan, steps)
    stats, result, decisions = moving_replay.execute(scene, shifted, plant)
    i = 3 + steps
    z, = shifted.depths[i]
    print(plant, steps, round(z, 2), round(float(z - result.cols["x"][10*i]), 2), decisions[2*i].line, stats["wait_s"])
PY
```

感謝 Geiger、Lenz、Urtasun 等人提供 KITTI 資料，引用 *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*，CVPR 2012。KITTI 衍生評估結果依 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 提供，限非商業研究。未提交來源影像、標註、定位、模型權重或偵測快取。
