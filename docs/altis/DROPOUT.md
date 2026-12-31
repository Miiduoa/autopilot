# 連續影像中斷與恢復

**模型仍給兩側車道線高分，無法證明鏡頭有正常更新。** 在 10 個片段中，有 3 段的兩個視角全黑後，最初 2 個來源幀仍同時達到 0.5 分。這 6 幀有 4 幀的原始影像反而沒達標。只比對相鄰影像是否完全一樣能找到完全凍結，但只加很小的亮度雜訊就會漏檢。

以下是離線感知與故障診斷。沒有車道真值、沒有讓控制器採用這些輸出，未模擬碰撞或誤煞。原始重播只供對照，與它相同不代表駕駛決策正確。所有改動限定於研究工具。

## 有歷史影像時模型如何反應

[實驗程式](../../openpilot/tools/corolla_sil/road_dropout.py)用 KITTI Tracking 兩段錄影切出 10 個互不重疊的片段，各 40 幀，共 400 張來源影像。0015 的故障開始幀為 30、110、190、270、350，0019 為 155、350、580、750、900。開始時的速度估計介於 0.006 和 38.428 km/h，有 4 段低於 0.36 km/h，車速只用於報表。此處沿用[單張影像使用的模型及輸入排列](LANES.md)，沒有道路平面外參，僅用 P2 內參重取樣。同一張影像近似兩個鏡頭。

每段先輸入 20 幀作為共同歷史，再比較 5 幀故障及 15 幀恢復。假設每秒 10 幀，原始資料沒有精確擷取時間。每幀送兩次以配合 20 Hz 介面。歷史共 40 個模型週期，不保證長期狀態已穩定。所有分支從相同的故障前狀態出發，另設一組跳過故障期並於第一張恢復影像清空狀態，這一組預先知道何時復原。

共有 2,300 次推論。去除共同歷史的 400 次，留下[逐週期結果](research/road_dropout.csv) 1,900 列，重跑輸出完全一致。每一對重播在 CSV 精度下除週期編號外都相同。以下每個分支對同一來源幀只計一次。統計兩側車道線分數都達 0.5 的幀數，以及相對原始重播、鏡頭前方 20 m 的估計中點差異絕對值達 0.5 m 的幀數。兩個門檻是研究對照，沒有用來決定是否可以接管。

|處理|故障期雙側達標／50|故障期差異達門檻／50|恢復期雙側達標／150|恢復期差異達門檻／150|恢復期最大絕對差 m|
|---|---:|---:|---:|---:|---:|
|原始重播|5|0|15|0|0|
|雙視角全黑|6|1|15|2|0.664|
|重複最後一張正常畫面|5|2|13|1|0.722|
|僅廣角黑畫面|5|0|15|0|0.025|
|恢復時清空狀態|無輸出|無輸出|13|2|1.061|

- 正常重播只有 0015 第 30 幀起的片段達到雙側門檻。凍結畫面後的 5 幀都維持達標，恢復後反而有 2 幀未達標。清空狀態的比較組也有同樣的 2 幀空窗。
- 0019 的 155 和 750 兩段，在雙黑後最初兩幀出現原始畫面未達標而故障畫面達標。加上 0015 的 30，一共 3 段出現黑畫面高分。
- 差異達 0.5 m 的 8 個分支幀次只出現在 0019 的 350 和 750 兩段，兩組分數都沒達到雙側門檻。5 個幀次發生於影像恢復後。最大差異來自 750 那段清空狀態後第 2 幀，橫向差 −1.06064 m。恢復後第 3 幀起，表中的中點和寬度差在儲存精度下均為零。未檢查所有隱藏狀態、其他模型輸出或超過 1.5 秒的後續狀況。沒有證據支持一律清空狀態。

## 能否從像素辨別影像失效

[獨立檢查程式](../../openpilot/tools/corolla_sil/road_health.py)在來源幀複製前處理兩段完整錄影，共 376 + 1,059 = 1,435 幀，其中 405 幀速度低於 0.1 m/s。兩段首幀只檢查明暗範圍，另有 1,433 對相鄰影像可比較。沿用上述故障時間，另對每種故障檢查故障後第一個正常幀。[1,915 列結果](research/road_health.csv)包括 1,435 個原始幀與 8 種 × 10 段 × 6 幀。新增的雜訊、不同步與遮擋案例只檢查像素，未經 ONNX 推論。

原始規則在任一視角亮度完全平坦，或其六個平面逐位元組和上一幀相同時發出警示。新增三組實驗在原始規則之外，檢查任一視角亮度最大與最小值之差是否不超過 8，或至少 99.9% 亮度樣點與上一幀的差是否不超過 k。k 取 1、2、4，亮度值為 8 位元整數。每個視角分別計算，任一觸發即計一次。原始影像視為未注入故障的對照，沒有專業人員確認其感測器狀態。

|警示幀數|原始規則|k=1|k=2|k=4|
|---|---:|---:|---:|---:|
|未注入的 1,435 幀|0|0|0|0|
|雙視角完全凍結／50|50|50|50|50|
|雙視角全黑／50|50|50|50|50|
|廣角全黑／50|50|50|50|50|
|凍結上疊加 ±1 雜訊／50|0|10|50|50|
|凍結上疊加 ±3 雜訊／50|0|0|0|10|
|全黑上疊加 ±3 雜訊／50|0|50|50|50|
|窄角落後 3 個來源幀／50|0|0|0|0|
|窄角下半部全黑／50|0|0|0|0|
|故障後首個原始幀／80|0|0|0|0|

雜訊對每個亮度樣點以固定種子獨立取整數均勻分布，超出 0 到 255 時截斷。k=2 可以涵蓋 ±1 的連續兩次雜訊差。改為 ±3 時會漏掉全部 50 幀，k=4 也只抓到 10 個起始幀。兩個視角不同步與局部遮擋都能提供有紋理且每次不同的影像。**不可將未發出警示解讀為可靠。**

下一步要比較有與無獨立擷取時間、幀號和分區遮擋檢查的差別，加入時間戳本身錯誤、靜止場景、低光及正常曝光改變的反例。仍欠 C3X 雙鏡頭原始資料、實機同步、失效時接管流程，以及台灣真實車道與行人實況的獨立標註。


## 重現與授權

先依[車道評估環境](LANES.md#重現與授權)設定 `out`、`cpu`、`model` 及執行緒數。以下 Bash 指令在相同 shell、儲存庫根目錄執行。已備齊[移動鏡頭資料](CAMERA.md#重現與授權)時可直接改用既有兩個 ZIP 和兩段完整的 .part，不需要其他模型。若主機不支援 Range，須從完整影像 ZIP 擷取相同位元組範圍。程式核對四個檔案的 SHA-256。

```bash
(
  set -e
  base=https://s3.eu-central-1.amazonaws.com/avg-kitti
  for name in calib oxts; do
    curl -fsSL "$base/data_tracking_$name.zip" -o "$out/data_tracking_$name.zip"
  done
  "$cpu" - "$out" "$base/data_tracking_image_2.zip" <<'PY'
from pathlib import Path
import subprocess
import sys
from openpilot.tools.corolla_sil.kitti_moving import SAMPLES
for key, part in SAMPLES.items():
  with (Path(sys.argv[1]) / f"{key:04d}.part").open("wb") as stream:
    for lo in range(part.start, part.end + 1, 16000000):
      hi = min(part.end, lo + 15999999)
      data = subprocess.check_output(["curl", "-fsSL", "--max-filesize", "16000000", "--range", f"{lo}-{hi}", sys.argv[2]])
      if len(data) != hi - lo + 1:
        raise ValueError("Incorrect range")
      stream.write(data)
PY
  "$cpu" -m openpilot.tools.corolla_sil.road_dropout "$out" "$model" --parts "$out" --csv "$out/road_dropout.csv"
  "$cpu" -m openpilot.tools.corolla_sil.road_health "$out" --parts "$out" --csv "$out/road_health.csv"
  for f in road_dropout road_health; do
    diff -q "$out/$f.csv" "docs/altis/research/$f.csv"
  done
  "$cpu" -m unittest openpilot.tools.corolla_sil.{test_road_dropout,test_road_dropout_evidence,test_road_health}
)
```

感謝 Geiger、Lenz、Urtasun 等人提供 KITTI，引用 *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*，CVPR 2012。衍生資料依 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 限非商業研究使用。未收錄原始錄影、定位檔或權重。
