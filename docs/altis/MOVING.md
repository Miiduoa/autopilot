# 移動鏡頭下的行人警示與煞停

**仍會接觸行人。** 在同一組移動鏡頭錄影中，提早預測橫穿可減少警示漏掉的畫面，但會增加額外警示。在路上真的需要煞車時，光有警示也無法保證煞得住。這裡比較的是桌面演算法，沒有修改 C3X、Toyota 控制、panda 安全限制、原廠 PCS 或加裝的全速域 ACC。

## 標註、視野與定位

本輪使用 [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) 訓練集 21 段共 8,008 幀，含 11,470 筆 Pedestrian 標註。使用公開的 Regionlets 行人框，未在 C3X 上執行影像辨識。訓練集也用來選片段和評估參數，結果不能當成獨立驗收。

- 以當下攝影機座標為準，行人底面中心在左右各 1.20 公尺、前方 0 至 20 公尺（不含 0）就算佔用。共有 735 幀、1,408 人次，分成 19 段連續佔用，包含片頭已有人。只有 0014、0015、0016、0017、0019 出現佔用。攝影車速低於 0.1、介於 0.1 至未滿 0.5、達 0.5 m/s 的佔用幀各有 347、25、363 幀。
- [範圍檢查](research/band.csv)中有 84 幀完全沒有標註列。依定義未計為佔用，無法據此認定前方淨空。另有 646 幀範圍內有其他類別中心，其中 624 幀沒有行人中心。若納入各具名類別中心或其旋轉框的橫向投影碰到左右各 0.9 公尺的範圍，維持中心深度限制，合計 1,625 幀。只將行人橫向擴至 1.50 公尺或前方擴至 24 公尺，取聯集有 900 幀。0019 第 694 至 740 幀在原範圍內有 47 幀空檔，向前擴至 24 公尺則全段有人。
- [定位檢查](research/motion.csv)採用 [KITTI 的 10 Hz 頻率](https://www.cvlibs.net/datasets/kitti/setup.php)，壓縮檔沒有逐幀原始時間戳。以 OXTS 北向、東向速度合成水平速率。比較 GPS 經緯度投影和水平速度梯形積分，兩者共用高度、姿態和相機外參，無法相互充當獨立真值。將整平相機座標經由雷射雷達、慣性量測單元的標定轉到世界座標，再轉回接收時刻的相機座標。
- 0019 第 478 幀的定位精度欄位 `posacc` 達 5.82 公尺。第 516 幀兩種算法對前兩幀至當下的位移估計相差 0.968 公尺。整段相對起點的位置差最高 12.70 公尺。0015 的兩幀位移差最高 0.149 公尺。全部 735 個佔用幀有 245 個的 `posacc` 超過 1 公尺，保留在評分內。

## 警示和逐人核對

Regionlets 取原始分數至少 1 的候選框，分數未校準。依相鄰畫面重疊程度貪婪配對（IoU 至少 0.30），以身高 1.70 公尺和 P2 投影矩陣估計框底中央的三維位置。另用 `labels` 直接提供拍攝時的標註身分和三維座標，診斷後續的延遲和決策問題。此對照在實車上不可得。

`now` 為同步對照。假設感知延遲 150 ms，在 10 Hz 評估時刻只能取得兩幀前的觀測，實際相差 200 ms。`stale` 直接沿用舊座標，`gps` 和 `integrated` 分別依兩種定位資料補償相機移動。`trend` 用同一追蹤編號最近連續 3 至 6 幀的世界座標估速，補償 0.2 秒橫移，速度限於 ±2.5 m/s。歷史不足時橫移為零，未預測行人縱向移動。`either` 採用積分補償或橫移補償兩者之一觸發的警示。

追加的 `far` 將 `either` 延伸至 35 公尺。`cross` 在同一深度範圍檢查從積分補償位置至再往後預測 1.5 秒的整段橫向路徑。評分仍使用當下 20 公尺範圍。兩者是看過結果後的敏感度測試。

下表使用 Regionlets，每幀重新判斷。漏警示以 735 個佔用幀為分母，移動中漏警示以其中 363 幀為分母。額外警示是其餘 7,273 幀中有警示者。逐人核對只在拍攝時按分數由高至低、IoU 至少 0.50 一對一配對，判斷接收時是否警示同一位行人。全部涵蓋要求當幀範圍內每人都配對且被選中。

|方法|漏警示|移動中漏警示|額外警示|正確涵蓋人次／1,408|全部涵蓋幀／735|有人時解除次數|
|---|---:|---:|---:|---:|---:|---:|
|now|9|3|130|1,155|541|5|
|stale|30|17|151|1,123|517|5|
|gps|29|15|166|1,125|513|5|
|integrated|24|10|166|1,140|528|5|
|trend|19|8|159|1,166|543|7|
|either|12|5|180|1,175|552|3|
|far|11|4|375|1,181|555|2|
|cross|4|1|608|1,198|568|2|

例如 `cross` 有 731 個佔用幀發出警示，但其中 9 幀完全沒有警示到對應行人。同步與延遲條件各有 1,186 和 1,205 人次能在拍攝時配對且接收時在範圍內。只在延遲組這 1,205 人次計算，`stale`、`integrated`、`trend` 的平均絕對橫向誤差依序為 0.199、0.183、0.104 公尺，深度誤差為 1.009、1.132、1.132 公尺。補償後深度誤差反而增加。`either`、`far`、`cross` 的座標誤差都沿用 `trend` 當下估計，未衡量未來位置精度。

連續佔用期間一次都沒警示才算整段漏警示，起始幀漏掉、之後才警示另算延遲。`stale` 整段漏掉 1 次，另有 13 次延遲。警示解除當下若無人，但後 5 幀有人，另記為提早解除，即使中途恢復警示也計入。未來標註僅用於事後評分。把 `cross` 警示多保留 3 或 12 幀，兩者漏警示都降為 2 幀，額外警示卻增至 952 和 1,422 幀。

[額外警示分類](research/moving_extra.csv)依下列順序互斥計數。後續有人進入可能是提前警示，也可能對象不同。沒有充足資料把其餘畫面一概算作誤煞。

|方法|後 15 幀出現佔用|片尾不足|當幀無標註列|其他物體中心|物體外緣|鄰近行人|其餘|合計|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|either|57|2|0|21|39|27|34|180|
|cross|182|11|0|33|47|44|291|608|

原始報表分為一般方法的[逐人統計](research/moving_public_counts.csv)、[保留時間](research/moving_public_policies.csv)、[連續事件](research/moving_public_events.csv)，及延伸距離的[逐人統計](research/early_public_counts.csv)、[保留時間](research/early_public_policies.csv)、[連續事件](research/early_public_events.csv)。

## 把警示送入縱向模擬

使用[一般方法](research/moving_public_replay.csv)和[延伸方法](research/early_public_replay.csv)兩份重播結果。選擇 0015 第 30、40、50 幀至第 165 幀的三段重疊路況，初速依序為 38.43、35.62、29.51 km/h。0019 採 155–225、580–740、900–1058 幀，初速為 13.73、4.09、12.81 km/h。初速取錄影車當下水平速率，巡航設定為四捨五入後的時速，最低設 30 km/h。這個設定會使低速片段加速。

- 虛擬 Corolla 車頭在起始相機前 1.50 公尺，沿起始視軸直行。追蹤可用先前歷史，警示只收片段起點以後拍攝的畫面。選中者依拍攝時的積分位姿轉至起點座標，取深度減車頭偏移及行人半長 0.30 公尺作為停讓界線。每 50 ms 取仍在車前最近的一條。每次新選中的一組界線會覆蓋舊組，沒有新目標時才依設定多留 0、3 或 12 幀。每個 10 Hz 觀測供兩個 20 Hz 更新週期使用。
- 沿用桌面路口測試的合成減速輸入，保留 3 公尺餘裕，要求減速度限於 0.5 至 3 m/s²。經現有縱向規劃、LongControl、Toyota CAN 和 panda 安全檢查，回授一般及慢反應兩種虛擬車的速度與位置。`wait_s` 記錄首次有可用界線，可能早於巡航啟用，無法當作煞車起始時間。並未測試實際視覺模型輸出、實車轉向、原廠緊急煞車或加裝模組。
- 將同一行人連續標註線性內插，對 100 Hz 車身軌跡逐區間檢查長 4.63、寬 1.80 公尺矩形與邊長 0.60 公尺行人方形的首次接觸。主要指標截止於首次接觸，速度為自車速度。沒有接觸且末 0.5 秒都靜止才算停到結束。重啟時刻檢查車頭前 20 公尺有無行人，這項檢查無法排除稍後再進入的行人。
- **只有虛擬車縱向運動有回授。** 影像和路人皆按原本錄影移動。每 0.1 秒檢查一次，虛擬車與錄影車的縱向位移差最高超過 85 公尺。沒有碰撞可能只是已經偏離攝影車的視野。`gps_contact` 用 GPS 位姿重建行人位置，對同一完整虛擬軌跡獨立計算首次接觸，沒有重新執行 GPS 控制。兩種參考下的首次接觸時間可能不同。

每列為同樣 6 個片段、2 種車輛模型，合計 12 個條件。不同方法可能共用同一模擬。表中最高速度僅取接觸時的自車速度，單位 km/h。翻轉是用 GPS 重評後，接觸與否改變的條件數。

|輸入|方法|多保留幀數|接觸|GPS 接觸|翻轉|停到結束|最高接觸速度|
|---|---|---:|---:|---:|---:|---:|---:|
|無警示|none|0|10|8|2|0|38.00|
|標註|either|0|6|7|1|0|33.44|
|標註|far|0|6|5|1|2|31.11|
|標註|cross|0|6|6|0|4|20.97|
|Regionlets|stale|0|6|6|0|2|33.44|
|Regionlets|integrated|0|6|6|0|2|33.44|
|Regionlets|trend|0|6|6|2|2|28.89|
|Regionlets|either|0|6|6|2|2|28.89|
|Regionlets|either|3|6|6|2|2|28.89|
|Regionlets|either|12|5|5|2|3|28.89|
|Regionlets|far|0|6|6|2|2|28.89|
|Regionlets|cross|0|6|7|1|3|19.10|
|Regionlets|cross|3|5|6|1|3|8.92|

### 保留的反例

1. **提早減速仍會碰到下一個人。** 0015 第 30 幀起的一般車，直接給拍攝時的標註，`either` 在 4.15 秒正面接觸 5 號行人，時速 30.47。`cross` 在 5.76 秒側面接觸 8 號行人，時速 2.25。改用 Regionlets 的 `cross`，同次側面接觸時速為 8.92。
2. **總數一致仍可掩蓋定位差異。** Regionlets 的 `either` 未延長警示時兩種定位都判 6 次接觸。0015 第 30 幀起的一般車從接觸改為無接觸，第 40 幀起則從無接觸改為時速 13.79 接觸。一般重播共 15 列、延伸重播共 5 列判定翻轉。
3. **曾煞停仍可能重啟碰撞。** 0015 第 50 幀起的一般車，Regionlets 的 `either` 在 4.39 秒停下，6.46 秒重啟，9.05 秒以時速 14.64 正面接觸 10 號行人。多等 12 幀時這一例沒有接觸，但在 7.54 秒重啟之後又停下。片段結束無法確認已安全通過。
4. **慢反應車未能避開，另一輛仍有不當起步疑慮。** 0019 第 900 幀起，Regionlets 的 `cross` 加 3 幀等待，一般車由接觸變成沒有接觸，但兩次重啟中有一次在車前範圍內仍有人。慢反應車在 3.38 秒以時速 3.75 側面接觸 86 號行人。錄影車前 20 公尺到第 937 幀才首次有人，虛擬車已超前。不能將失敗單獨歸因於偵測器。

## 額外警示有多少減速代價

[選片紀錄](research/moving_selection.csv)保留所有 21 段的候選數。共 13 段有 1,804 個重疊候選，每段候選長 6 秒，含首尾 61 幀。要求每幀有標註列，排除前述類別、外緣和行人擴大範圍內的佔用，且 `posacc` 不超過 1 公尺。初速至少 0.5 m/s，片段內相對起點橫移不超過 2 公尺，方向差不超過 5 度。每段取 0.8 至 5.0 秒間 `cross` 警示幀最多、至少 1 幀的候選。同分先選 `either` 警示較多者，再選較早開始者。最後留下 8 段，刻意挑出有警示的情況。

[減速對照](research/moving_controls.csv)每方法 16 個條件，均沒有完全停下或接觸行人。只統計速度大於 0.3 m/s 時的峰值減速度。

|方法|出現可用停讓界線|峰值超過 1 m/s²|最高峰值 m/s²|
|---|---:|---:|---:|
|無警示|0|0|0.04|
|either|6|0|0.14|
|cross|16|0|0.88|
|cross 多留 3 幀|16|9|2.16|

0002 第 63 至 123 幀，一般車多留 3 幀後峰值由 0.25 增至 1.35 m/s²。0019 第 810 至 870 幀，一般車多留 3 幀比無警示少走 19.35 公尺。這些情境無法估計道路誤煞率。若看同一橫向範圍內超過 20 至 35 公尺的中心點，0019 有 5 幀有行人，0002 有 4 幀有其他類別，0005 和 0018 各 61 幀都有其他類別。沒有足夠證據判定這些煞車是否必要。

三份重播表各自依輸入合併完全相同的模擬，`run` 編號只在各表內有效。一般、延伸與減速對照分別執行 138、64、52 次，共 254 次，產生 156、72、64 列比較。不能將每一列視為相互獨立的道路試驗。另重跑 0019 第 900 幀起的兩個延伸等待案例，逐欄核對結果一致，這兩次重跑未重複計入場次。重新生成定位、範圍、行人警示和額外警示分類等 9 份報表，均與原輸出逐位元組相同。

下一步是在 0015 和 0019 的完整原始影像上重新做偵測，沿用相同片段和兩種車輛模型，核對新失敗與警示代價。另需建立會隨自車動作更新視野的閉迴路，並取得台灣 Altis 車型、實際 C3X 和加裝 ACC 的獨立驗證資料。

## 重現與授權

在[已完成編譯的開發環境](RESEARCH.md#重新執行)中，從儲存庫根目錄使用 Bash。以下指令只需標註、標定、公開偵測與定位壓縮檔，讀入前驗證雜湊。結果存入暫存目錄，最後的報表測試會讀取儲存庫中的 CSV。可以用下列 `diff` 對照重跑結果。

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
  python -m openpilot.tools.corolla_sil.kitti_motion "$dir" --all --csv "$dir/motion.csv"
  python -m openpilot.tools.corolla_sil.kitti_band "$dir" --csv "$dir/band.csv"
  python -m openpilot.tools.corolla_sil.moving_eval "$dir" --out "$dir"
  python -m openpilot.tools.corolla_sil.moving_eval "$dir" --out "$dir" --anticipate
  python -m openpilot.tools.corolla_sil.moving_extra "$dir" --csv "$dir/moving_extra.csv"
  python -m openpilot.tools.corolla_sil.moving_replay "$dir" --csv "$dir/moving_public_replay.csv" --jobs 2
  python -m openpilot.tools.corolla_sil.moving_replay "$dir" --csv "$dir/early_public_replay.csv" --anticipate --jobs 1
  python -m openpilot.tools.corolla_sil.moving_controls "$dir" --out "$dir" --jobs 1
  for f in "$dir"/*.csv; do diff -q "docs/altis/research/$(basename "$f")" "$f"; done
  python -m unittest \
    openpilot.tools.corolla_sil.{test_kitti_band,test_kitti_motion,test_kitti_moving,test_moving_projection,test_moving_eval,test_moving_events} \
    openpilot.tools.corolla_sil.{test_moving_extra,test_moving_evidence,test_moving_replay,test_moving_controls,test_moving_replay_evidence}
)
```

使用 Geiger、Lenz、Urtasun 等人提供的 KITTI 資料，引用 *Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite*，CVPR 2012。KITTI 衍生評估資料依 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 提供，限非商業研究。儲存庫未隨附影像、逐幀定位、標註、偵測快取或模型權重。
