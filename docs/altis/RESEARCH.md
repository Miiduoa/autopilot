# Altis 1.8 汽油版與 comma 3X 離線研究

**結論為不具備上路驗證條件。** 本分支保留原車控制程式、panda 限制及駕駛監控。新行人追蹤與彎道預測只在開發電腦的模擬中執行。導航修正僅涉及定位、路線和提示資料。以下測試沒有接觸車機或實車。

基底為 [Miiduoa/autopilot 96643b0](https://github.com/Miiduoa/autopilot/tree/96643b09cc039ea7329463d6b2799f0e6dcffe6a)，已含 sunnypilot。模擬指定非油電的 `TOYOTA_COROLLA_TSS2`。2019 年 11 月的日期不足以確認台灣車型。加裝全速域 ACC 的車還要核對模組、線組位置、韌體辨識與低速退出條件。本文不假定該模組遵守原廠行為。

## 實際執行的範圍

|能力|證據|仍缺少的證據|
|---|---|---|
|偵測行人|獨立 COCO 偵測器對公開照片的逐框評分|C3X 的模型、鏡頭標定、距離與速度估計、連續遮蔽和夜雨影片|
|橫穿、停步、遮蔽|假設有合成的行人位置，再經實際 RadarD、縱向規劃、控制、Toyota CAN、panda 與模擬車|照片偵測結果沒有接入此迴路。沒有實際 PCS 制動或後車追撞模型|
|跟車與停走|既有虛擬車、錄製前車軌跡、ACC_TYPE 1 和 2、低速退出反例|模組對 CAN 的實際改寫、坡道溜車、煞車保持所需力量|
|導航|離線路線和 GPS 重播，檢查轉彎提示、抵達、斷訊和恢復|實機 C3X 介面、線上路徑服務及導航到操控的連接|
|轉彎|已知道路幾何，縱向閉迴路搭配離線運動學估計|實際橫向回授、路線選擇、路口讓行、側向障礙物與輪胎側滑|
|換道意圖|虛擬 Toyota 訊框、路緣判斷、方向盤施力和盲點狀態|側後方車流、駕駛監控、換道軌跡和實際轉向|
|號誌與停止線|獨立紅綠燈時間表與合成觀測，量測車頭越線時刻與速度|辨識號誌、對應車道、停止線定位、黃燈和路權|
|無保護轉彎、圓環、自主換道和停車|本輪無功能驗收證據|需逐項建立獨立場景和感知、決策、控制整合測試|

沒有同條件的 Tesla 參考輸出。測試成功只表示斷言成立，例如原有 `LIMIT` 與 `WHATIF` 共七個案例都預期碰撞，其中包含漏看行人及低速退出。不可把通過率換算成道路安全性或 FSD 達成率。

## ACC 與原廠緊急煞車

以 36 km/h 起步、巡航目標 60 km/h，巡航已接合，模型未回報前車。於模擬第 3 秒至第 4 秒前，虛擬原廠相機回報 PCS 緊急煞車。Toyota CarState 解析出 `stockAeb`，兩種 ACC_TYPE 各有 **34/34** 筆新送出的 ACC 請求為正，峰值均為 **+1.997 m/s²**。只計算經過安全層並由虛擬車成功解碼的新訊框。解碼失敗或同一時刻重複傳送會中止測試，避免把沿用的舊指令當作新請求。

這是衝突輸入測試。沒有重現原廠緊急煞車對車速的影響、加裝模組、整個 selfdrived 或 ECU 如何選擇請求。不能推斷實車會加速或原廠 AEB 失效。獨立的 PCS 測試同時確認此組設定可轉送原廠訊框，並拒絕主機自行發送作用中的 PCS 煞車訊框。轉送成功也無法證實制動優先權。

如有**既存**的 rlog，可在本機執行 `python -m openpilot.tools.corolla_sil.drive_check rlog.zst`。只分享遮蔽敏感資料後的文字摘要。檢查器只比對鏡頭側有效 AEB 與 50 ms 內新送出的非取消 ACC 訊框，50 ms 是離線篩選窗，同一批收到的訊框無法還原批次內的發送先後。未觀測到重疊、沒有資料、程式回傳 0 都無法證明安全。**不要為了取得樣本而觸發 AEB、對人測試或上路試跑。**

停車與起步分析另設 100 ms 的加速度請求有效期。取消只算在收到訊框當下，和駕駛踩煞車分開記錄。指令過期、資料損壞或順序異常時，不沿用上一次的加速度值。若車輛開始移動時指令缺失，會發出警告。這些時間窗只用於篩選紀錄，無法確認實車的控制延遲。

## 前車與彎道重播

資料取自倉庫既有的 [commaCarSegments 衍生軌跡](../../openpilot/tools/corolla_sim/README.md)。`gas18` 是 53 輛 1.8 汽油 CVT，`tw` 是 7 輛台灣製車輛，多為油電。沒有車主這輛車的量測。不同測試器的碰撞定義不同，不能合併加總。

|場景來源|跟車計分／輸入|車距小於 0.4 m|彎道輸入|超過轉向能力累計逾 0.3 秒|
|---|---|---|---|---|
|gas18|316／381|0|151|14|
|tw|89／101|0|11|2|
|人工場景|19／19|2|8|0|

[跟車逐項結果](research/long.csv)用目前分支的 `current` 和一般跟車設定 `standard`。前車軌跡來自錄製的雷達資料或預定腳本，模擬車在遇到新前車時若已偏離錄製條件，重播會提前終止。少於 200 筆且未觸發門檻的 77 段列為 `scored=False`。長度足夠的重播也可能只涵蓋原始片段的一部分。首次車距小於 0.4 m 就以 `crash=True` 標示，截斷後續資料並將最短碰撞時間指標歸零。這是保守警戒門檻，無法確證車身實際接觸。非事件的最短碰撞時間略過前 3 秒，無相對逼近時程式用 99 秒代表。

兩次事件分別是 60 km/h 前車以 5 m/s² 急煞和 110 km/h 前車以 6 m/s² 急煞，觸發時的間距為 0.362 m 和 0.273 m。本次完整跑過 501 個情境後修改了評分方式，再重跑全部 77 段未計分資料與 2 個事件。其餘 422 筆只沿用評分修正不影響的欄位。

[彎道逐項結果](research/curve.csv)比較速度平方乘曲率與速度對應的轉向能力估計。車速大於 3 m/s 才計分，超限秒數是各時間點累加。18 個場景曾超限，16 個累計超過 0.3 秒。已假設知道道路幾何，沒有模擬車道保持，不能推算實際會越線多少次。

## 照片中的行人

[逐張照片評分](research/people.csv)涵蓋原始資料共 170 張影像與 423 個標註，全部納入。只看 COCO 的 person 類別，按信心值由高至低配對，每個標註只能被配對一次，偵測框與標註框交集除以聯集至少 0.5。未配對的偵測包含可能未標註的路人或重複框，不能直接當成誤煞次數。小目標定義為原圖中標註高度不到 100 像素，僅有 17 個，不能用像素高度推算本車距離。

|輸入|信心門檻|配對成功|漏檢|未配對偵測|小目標漏檢|
|---|---|---|---|---|---|
|原圖|0.25|408|15|126|10|
|原圖|0.50|378|45|50|16|
|原圖|0.75|330|93|20|16|
|亮度乘 0.25|0.25|402|21|120|9|
|亮度乘 0.25|0.50|371|52|41|15|
|亮度乘 0.25|0.75|312|111|16|17|

亮度調整是同一批輸入的壓力測試，沒有真實夜間的曝光、動態模糊、眩光與雜訊。這個資料集也不能量測沒有行人的長路段上每公里的誤報率。

### 分區放大對照

[分區結果](research/tiled.csv)在原圖之外再偵測四個部分重疊的區域，移除碰到裁切邊界的框，最後做非極大值抑制。每張圖需要五次推論，尚未在 C3X 量測耗時或功耗。這是同一組照片的探索性比較。

|輸入|信心門檻|配對成功|漏檢|未配對偵測|小目標漏檢|
|---|---|---|---|---|---|
|原圖分區|0.25|414|9|300|3|
|原圖分區|0.50|396|27|155|7|
|原圖分區|0.75|362|61|98|7|
|亮度乘 0.25 分區|0.25|408|15|280|3|
|亮度乘 0.25 分區|0.50|385|38|162|7|
|亮度乘 0.25 分區|0.75|342|81|92|8|

在原圖、信心門檻 0.50 下逐張比較，18 張配對數上升、2 張下降、150 張相同。小目標漏檢由 16 個降到 7 個，但未配對偵測多了 105 個。直接將原圖門檻降至 0.25，總漏檢與未配對偵測都比門檻 0.50 的分區法少，小目標漏檢則多 3 個。

## 行人橫穿

模擬車長 4.63 m、寬 1.78 m，行人用邊長 0.60 m 的正方形表示。合成行人於巡航 3 秒後出現。連續比較行人佔用車道的時間與 100 Hz 車身前後緣軌跡，包含車頭通過後的側面碰撞。接觸以後的車速和減速度不計分。CSV 的 `impact_kph` 是接觸瞬間的本車縱向速度，`first_lead_s` 和 `contact_s` 從行人出現起算。空白速度表示沒有該事件。無接觸只表示在觀測時間內未接觸。

1. `in_path` 只在已觀測到的人進入車身掃過的寬度時回報前方目標。
2. `projected` 用前後兩筆位置估算橫向速度，向前推估 2.5 秒。若預期進入路徑，提前回報目標。追蹤中斷最多外推 0.6 秒。
3. `retained` 另試驗將最後觀測到的潛在衝突保留最多 3 秒。這會把已經停在路旁的人誤判為仍有衝突。

三者都假設合成追蹤在可見期間位置準確，沒有雷達目標，對每個被選中的合成目標注入固定的前車信心值 0.9（並非量測的辨識率）。這些都是研究用假設，並未量測現有行車模型在此路況會做什麼。不可直接將行人框轉成前車或用這些參數控制實車。

[第 2 輪逐項紀錄](research/crossings.csv)包含 17 種場景、兩種車輛反應和三種回報方式，共 102 次。各場景刻意包含漏檢和極限反例，不能當成真實路況的碰撞機率。

|回報方式|一般車接觸|較慢車接觸|合計|行人未進入車身範圍但減速超過 1 m/s²|
|---|---|---|---|---|
|進入範圍才回報|13/17|13/17|26/34|0/6|
|提前外推|6/17|8/17|14/34|4/6|
|外推且保留衝突|5/17|7/17|12/34|4/6|

最後一欄只計算 `wait_at_curb`、`turns_to_wait` 和 `curb_loss`。門檻是為了比較測試，沒有認定該減速一定不必要。當行人在第 1.5 秒到 4.5 秒間被遮擋且停在車道中，延長保留時間可避免兩次碰撞。但在相同遮蔽下，行人若停在車道外，兩種預測仍會減速。重點反例包括以下三種。

- `close` 在 50 km/h、行人突然出現在前方 12 m 時，三種方法都接觸，一般車約 48.84 km/h，較慢車約 49.61 km/h。
- `miss` 全程漏檢時，車輛約以 30 km/h 接觸。行人辨識本身是必要條件。
- `urban` 在 50 km/h、45 m 的情境，兩種預測都能讓一般車停下，較慢車仍以 14.78 km/h 接觸。只看一組車輛參數會誤判成成功。

### 加入位置誤差

[逐情境統計](research/tracks.csv)採用 8 個情境、每個情境 100 組相同的隨機序列，分別測兩種估計方法。每 50 ms 的橫向位置加入標準差 0.10 m 的獨立常態誤差，另有 5% 的機會沒有觀測。這些是假設，縱向距離仍然準確。兩種方法都沿用 `retained` 的遮蔽處理，只改變橫向速度估計。第一種用最近兩次觀測的差分，第二種對最近 0.4 秒至少 5 筆觀測做直線擬合。人在車道內時無須等滿 5 筆。

以定速到達行人位置前為比較時間窗。每組序列只要回報過一次就計入 `ever_flagged`。站在路旁不動時，曾被當成衝突的序列從 100/100 降到 13/100。一般步行橫穿時，標記來回切換的平均次數從 20.86 降到 1.34，但首次回報時間也從 0.378 秒延後至 0.528 秒。這項統計沒有模擬車輛反應。

[另外的閉迴路重播](research/noise.csv)固定選用第 0 組序列，每個情境再跑兩種車輛和兩種估計方法。路旁靜止場景中，兩種車都從誤停改善為維持車速。但行人在 17 m 前跑過時，一般車從未接觸變成以 16.41 km/h 接觸，較慢車的接觸速度從 19.08 升至 21.55 km/h。在這一組序列的 16 次比較中，接觸次數從 4 次上升至 6 次。擬合方案仍需重新設計，不能只以標記穩定程度選擇方法。

## 號誌遺失與停止線

[36 次閉迴路結果](research/signals.csv)涵蓋 9 種觀測時間表、兩種車輛和兩種處理方式。測試以合成的 `model.action` 輸入縱向規劃器，紅燈被看見後假設停止線距離完全準確。實際燈色時間表只用於評分。起始車速 30 km/h，停止線在前方 36 m，只有 `outage_at_stop` 從靜止、前方 2 m 開始。原本為紅燈的場景在第 10 秒轉綠，每次觀察 16 秒。越線前最低速不包含越線後的停車。未越線時，越線速度留白。

|觀測處理方式|起初紅燈，紅燈越線|起初紅燈，轉綠後越線|起初紅燈，始終沒越線|始終綠燈，沒越線|
|---|---|---|---|---|
|只看當下|8/14|6/14|0/14|0/4|
|保留紅燈直到連續看到 0.5 秒綠燈|4/14|8/14|2/14|2/4|

- 接近路口或已停車時若失去號誌，保留紅燈避免了 4 次紅燈越線。若把綠燈誤認為紅燈 0.2 秒後就失去訊號，兩輛車都會停在綠燈前直到觀測結束。
- 兩種方法遇到全程漏看紅燈，均以約 30 km/h 越線。第 3 秒才第一次看到紅燈時，一般車以 19.86 km/h、較慢車以 23.53 km/h 越線。僅靠記住先前的燈色無法處理這些案例。

## 轉向限制與導航提示

[8 次轉彎的原始數據](research/turns.csv)包含一般與較慢車輛各一次 18 m 左轉和 12 m 右轉，兩個方向各比較彎道限速開關。所有案例都以 50 km/h 接近已知的 90° 路線。運動學模型將縱向位移當成後軸行程，以 1.80 m 車寬、3.50 m 車道寬及車軸左右端估算餘裕，負值代表越線。沒有計入車身前後懸，也未模擬實際輪胎、轉向控制器、路口動態或回授修正。

|真實延遲的模擬設定|限速開啟後越線|另加入 0.12 秒路線預視後越線|
|---|---|---|
|0 秒|1/4|1/4|
|0.12 秒|4/4|1/4|
|0.32 秒|4/4|4/4|

預視只使用當時速度與事先已知的路線曲率。在較慢的車輛上，即使延遲恰為 0.12 秒並加入預視，12 m 右彎仍越線約 0.60 m。關閉彎道限速時，四種路況在各種延遲下都越線。這些數據說明估錯延遲會造成風險，無法用來指定實車參數。

`navd` 修正了在 GPS 中斷或取得路線期間定位逾期時，仍將舊指示標成有效的問題。收到新的有效定位才恢復指示，保留已計算的路線。這個修改沒有替 C3X 加入新的導航畫面，也沒有把導航提示交給方向盤控制器。變更目的地會清除舊路線，缺乏新定位時暫停請求。若取得路線期間取消或更換目的地，會捨棄舊回應。經緯度超出範圍、非有限數值或目的地無效時，不使用它們計算路線。收到缺少步驟、幾何不完整或距離時間無效的路線時，不發布部分路線。19 項既有與 9 項新增的導航測試通過，路線請求用了模擬回應。

**C3X 的導航現況**由此分支的程式碼判讀，尚未取得使用者的裝置狀態。

- [程序設定](../../openpilot/system/manager/process_config.py)要求行駛狀態及 `NavigationEnabled` 才會啟動 `navd`、`mapsd`。這個選項在[參數表](../../openpilot/common/params_keys.h)預設關閉。
- [大螢幕設定頁](../../openpilot/selfdrive/ui/sunnypilot/layouts/settings/settings.py)未接上導航面板。小螢幕介面的路線顯示不能當作 C3X 已支援的證據。
- `navd` 發布路線與轉彎提示，`mapsd` 可取用路線產生地圖影格。在[原有模型程序](../../openpilot/selfdrive/modeld/modeld.py)及 [sunnypilot 模型程序](../../openpilot/sunnypilot/modeld_v2/modeld.py)都未找到以此路線進行轉向或煞車的輸入。

地圖速限與導航提示分開測試。假設 500 m 處從 90 降到 80 km/h，模擬地圖在第 1 秒最後更新，第 24 秒恢復。開啟速限輔助時，一般車輛、較慢車輛通過標誌的速度從正常更新的 80.44、81.20 km/h 變成中斷時的 90.00、90.00 km/h，恢復後才降到 79.99、79.97 km/h。解析器在資料過期後將當前速限清零，但規劃器仍可沿用上次有效值。只顯示速限時，兩種車輛的指令均不受中斷影響。這一輪沒有更改實車速度控制。

## 換道意圖的限制

4 項回歸測試涵蓋預設的駕駛施力確認、方向、盲點訊號、低速、踩煞車與每次打燈只觸發一次等條件。另用 `probe_coverage_gaps` 檢查以下風險。這些結果只描述規劃意圖，沒有執行方向盤操作。

- 假設車速 60 km/h，啟用選配的 0.5 秒模式及路緣檢查，但模擬車沒有 BSM 盲點偵測。左外側標線缺失且路緣不確定時，打方向燈後 0.55 秒仍出現左換道請求。
- 已開始換道後才出現鄰車盲點訊號，下一幀換道請求仍在。開始前有阻擋條件，無法據此保證中途會取消或避讓。
- 有盲點偵測且未警示時，若從打燈當下才觀測到左側路緣，0.55 秒出現左換道請求，0.95 秒路緣阻擋訊號才生效，1.5 秒時請求仍在。若提前 1.25 秒持續觀測到該路緣，則未出現請求。

## 重新執行

在獨立的 Linux 開發機上以 Python 3.12 執行。模擬只需要最小編譯和指定子模組。測試需要本機 IPC，導航測試使用本地測試伺服器。

```bash
git submodule update --init --depth 1
uv sync --frozen --all-extras
source .venv/bin/activate
(
# 既有測試會清理暫存日誌，請勿使用存有個人資料的目錄
unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
export OPENBLAS_NUM_THREADS=1
scons -j4 --minimal openpilot/common openpilot/cereal msgq_repo openpilot/selfdrive/controls/lib/longitudinal_mpc_lib
python tools/test_runner.py -j4 openpilot/tools/corolla_sil openpilot/selfdrive/navigation/tests openpilot/tools/corolla_sim/tests openpilot/sunnypilot/tools/altis_sim openpilot/sunnypilot/selfdrive/controls/lib/tests/test_steer_limit_speed.py
python -m unittest opendbc.safety.tests.test_corolla_pcs
python -m unittest openpilot.tools.corolla_sil.test_lane_change.TestCorollaLaneChange.probe_coverage_gaps
python -m openpilot.tools.corolla_sil.crossing --csv /tmp/crossing.csv
python -m openpilot.tools.corolla_sil.tracking_noise > /tmp/tracks.csv
python -m openpilot.tools.corolla_sil.tracking_noise --closed-loop > /tmp/noise.csv
python -m openpilot.tools.corolla_sil.signals > /tmp/signals.csv
python -m openpilot.tools.corolla_sil.route_turns > /tmp/turns.csv
python openpilot/tools/corolla_sim/run.py --json /tmp/corolla.json
python -m openpilot.tools.corolla_sim.export /tmp/corolla.json /tmp/altis-research
python -m openpilot.sunnypilot.tools.altis_sim.run --config stock light_hold --plants all --json /tmp/hold.json
# 找到重疊會回傳 1，應保留此結果供審查
python -m openpilot.tools.corolla_sil.pcs_overlap
)
```

### 獨立影像測試環境

公開照片來自 [Penn-Fudan Database for Pedestrian Detection and Segmentation](https://www.cis.upenn.edu/~jshi/ped_html/)，由 Wang 等人提供。模型是 [TorchVision SSDLite320 MobileNetV3 Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) COCO 權重。依各自授權使用，倉庫未收錄圖片或模型。測試程式核對原始檔案 SHA-256 後才載入，未用這批照片訓練或微調模型。

```bash
uv venv /tmp/ped-eval --python 3.12
uv pip install --python /tmp/ped-eval/bin/python --index https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu' 'torchvision==0.23.0+cpu' numpy pillow
curl -fL https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip -o /tmp/PennFudanPed.zip
curl -fL https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth -o /tmp/ssdlite.pth
/tmp/ped-eval/bin/python openpilot/tools/corolla_sil/pedestrian_eval.py /tmp/PennFudanPed.zip /tmp/ssdlite.pth --csv /tmp/people.csv
/tmp/ped-eval/bin/python openpilot/tools/corolla_sil/pedestrian_eval.py /tmp/PennFudanPed.zip /tmp/ssdlite.pth --tiles --csv /tmp/tiled.csv
```
