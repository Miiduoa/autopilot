# 第 77 組為何沒來得及煞停

[上一輪的反例](EDGE.md)使用 KITTI 0015、第 30 至 165 幀、較慢的假設車輛反應、影像到收件延遲 0.5 秒。這次把低分框也列出來，再用相同權重多看三個局部區域。**第一次收到並選中第 5 號行人提早 1.2 秒，四種設定仍都接觸行人。** 同一時刻的模擬車和拍攝車已相差數公尺。這些速度只描述固定影片搭配虛擬車的演算結果，無法預測這輛 Altis 的煞停表現。

![第 77 組從拍攝、追蹤到虛擬車輛反應的時間線](research/focus_timeline.svg)

## 時間花在哪裡

以第 30 幀為零秒。[逐幀紀錄](research/focus_match.csv)將同一來源同幀內的候選框與標註按 IoU 至少 0.50 一對一配對。追蹤前後分開算。表中的 `alert` 是該來源在去重、連續確認及收件前的判定。行人編號只用於事後評分與追溯，控制器看不到標註或未來事件。下表時間單位為秒。

|第 5 號行人的事件|原五區|新增局部區域|
|---|---:|---:|
|標註首次出現，第 43 幀，遮蔽代碼 2|1.30|1.30|
|首次有框配對，括號為分數|1.80（0.286）|1.70（0.491）|
|追蹤輸出首次配對|3.40（0.944）|2.00（0.640）|
|配對的框首次觸發警示|3.40|2.20|
|虛擬車收到並選中|3.90|2.70|

原五區在第 48、51、56、60、61、63 幀已有框配對，但分數全低於建立軌跡所需的 0.50。第 64 幀才有追蹤輸出配到這個人。局部放大的第一個配對只早一幀，主要差異發生在第 50 至 52 幀，連續三幀分數 0.640、0.934、0.965，讓原有的追蹤與進入路徑判定更早取得足夠資料。

## 選中目標後還剩多少距離

[車輛與收件明細](research/focus_trace.csv)以速度積分的位置為主要判定，再以錄影 GPS 位移另算接觸。此表 `first_s` 表示首次選中目標的時間。每列都先選到第 5 號，合成輸入都是 −3.0 m/s²。規劃值、虛擬 ACC 送出值和模擬車實際加速度分別取接觸前首次達到 −0.5 m/s² 的時刻。原五區在接觸前的最大模擬減速度只有 0.071 m/s²。

|設定|選中時估計餘距 m|規劃 s|送出 s|車輛減速 s|接觸 s|接觸 km/h|GPS 判定 km/h|
|---|---:|---:|---:|---:|---:|---:|---:|
|原五區 `prior`|0.83|3.90|4.02|未達|4.0764|38.00|37.98|
|加局部框 `extra`|13.60|2.70|2.79|3.16|4.1445|31.11|29.91|
|局部框另需連續確認 `confirmed`|13.60|2.70|2.79|3.16|4.1445|31.11|29.91|
|確認後局部框另晚 0.1 秒 `late`|12.55|2.80|2.91|3.28|4.1234|32.48|31.38|

餘距是首個獲選目標的估計縱向位置減去虛擬車位置。作量級比較，若目標固定、車速 38.08 km/h、零等待且立刻維持 3 m/s² 減速，直線停下也需約 18.65 m。影像中的行人會移動，框高推估的距離有誤差，車身也有長寬。不能拿這個算式當成安全距離或車輛能力。

## 固定影片的限制

在同一時間比較模擬車縱向位移和拍攝車沿初始相機前軸的位移，正數表示模擬車前進較多。取樣頻率 10 Hz。

|設定|用作首選的影像拍攝時 m|選中時 m|積分接觸前最大絕對差 m|
|---|---:|---:|---:|
|原五區|+7.40|+10.41|11.07|
|加局部框、連續確認|+2.37|+4.07|11.05|
|局部框另晚 0.1 秒|+2.37|+4.48|11.25|

四組都在 1.6 秒第一次超過 1 m，2.1 秒第一次超過 2 m。即使只看相差不超過 2 m 的連續開頭，最後一幀也只有 2.0 秒，還沒收到局部警示。拍攝車、行人與遮蔽物不會依模擬煞車重新成像。提早收到訊息值得再測，但實際避撞仍待能隨車輛位置更新視野的閉迴路試驗。

## 方法與重現

[圖片推論](../../openpilot/tools/corolla_sil/focus_image.py)沿用 COCO SSDLite320 MobileNetV3 的權重，另在畫面垂直中央取三個正方形，邊長為畫面高的 60%，水平中心在畫面中點及左右各偏移畫面高的 35%。剔除貼近裁切邊緣 2 像素內的框，跨區做 IoU 0.50 非極大值抑制，保留分數至少 0.25、原圖高度小於 100 像素的行人框。這些區域是為了檢查已知失敗所選，無獨立驗證效力。

[兩路追蹤](../../openpilot/tools/corolla_sil/focus_pair.py)各自使用原有追蹤規則和[框高擾動判斷](EDGE.md#變更與重現)。保留所有原五區警示。新增框若與同幀原警示 IoU 至少 0.50 就不再送出。連續確認僅限制新增框，要求同一軌跡有連續三幀、現在和前兩幀中至少一幀分數各達 0.50。額外延遲僅作用於新增框。沒有量過 C3X 上多跑三區會讓原管線慢多少。收件時若有多框，保留排序和重複值，[逐項回查](../../openpilot/tools/corolla_sil/focus_trace.py)實際獲選的目標。

依[環境與授權](CAMERA.md#重現與授權)準備模型、編譯環境、KITTI 標註、定位資料、0015 的完整影像片段和分區偵測快取。用 `dir` 指向含 `0015.part` 和 `cache` 的目錄。從儲存庫根目錄以 Bash 執行。

```bash
(
  set -eu
  unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  root=docs/altis/research
  out=$(mktemp -d)
  /tmp/ped-eval/bin/python -m openpilot.tools.corolla_sil.focus_image "$dir" /tmp/ssdlite.pth --out "$out" --keys 15
  python -Werror::RuntimeWarning -m openpilot.tools.corolla_sil.focus_trace "$dir" --cache "$dir/cache" \
    --focus "$out" --reports "$root" --out "$out"
  python -m openpilot.tools.corolla_sil.focus_plot "$out" --svg "$out/focus_timeline.svg"
  for f in focus_trace.csv focus_match.csv focus_timeline.svg; do diff -q "$out/$f" "$root/$f"; done
  python -m unittest openpilot.tools.corolla_sil.{test_focus_image,test_focus_pair,test_focus_trace}
)
```

感謝 Geiger、Lenz、Urtasun 等人提供 KITTI 資料。引用 *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*，CVPR 2012。KITTI 衍生評估結果依 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 提供，限非商業研究。未收錄影像、完整標註、定位檔、權重或模型快取。
