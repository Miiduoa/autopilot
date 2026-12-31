# Altis 1.8 汽油版與 comma 3X 離線研究

**結論為不具備上路驗證條件。** 本分支保留原車控制程式、panda 限制及駕駛監控。行人追蹤與彎道預測只在開發電腦離線執行。導航修正僅涉及定位、路線和提示資料。以下測試沒有接觸車機或實車。

基底為 [Miiduoa/autopilot 96643b0](https://github.com/Miiduoa/autopilot/tree/96643b09cc039ea7329463d6b2799f0e6dcffe6a)，已含 sunnypilot。模擬指定非油電的 `TOYOTA_COROLLA_TSS2`。2019 年 11 月的日期不足以確認台灣車型。加裝全速域 ACC 的車還要核對模組、線組位置、韌體辨識與低速退出條件。本文不假定該模組遵守原廠行為。

## 行人交會時間與估距誤差

[連續時間重評與 27 次估距測試](OCCUPANCY.md)顯示，第 104 組按 0.1 秒取樣時，原設定與連續確認版結果相同。更細查後，連續確認版多出約 54 毫秒會發生接觸的區間。區間中點重算為 17.03 km/h 側碰。第 85、88 組補回停讓位置也出現取樣漏掉的新增接觸區間。

第 111 組以九種估距和估速條件，各跑三種預測。速度積分和 GPS 重建各判定 20 組有接觸，只有 13 組同時判定有接觸。部分設定出現 21.24 km/h 正面接觸。這批重播仍缺獨立資料與硬體驗證。

重跑下節 754 項，另有[交會時間、警示與估距 31 項](OCCUPANCY.md#重現與授權)。主環境分批 672 加 13 項，獨立 CPU 環境 100 項，共 785 項符合斷言，包含要求重現已知碰撞的測試。

## 行人警示互相取代的反例

[逐幀追查](REPLACEMENT.md)發現第 25、85、88 組在同一段 KITTI 0015 錄影中，把第 5 號行人仍在前方的停讓位置，換成第 8 號行人已落在車後的停讓位置。新版本將原有和延長預測的警示分開保留，分別測試缺少時補回及每次選較近位置。接觸速度回到 1.7 秒原設定，沒有避免這些接觸。

[624 列配對比較](BOUNDS.md)中，108 組行人重播的接觸次數沒有因補回而減少。按速度積分，延長版仍為 46 組，連續確認版仍為 54 組。第 85 組移動評分位置後出現 16.92 km/h 的新增側碰。[合成反例](REPLACEMENT.md#提早減速造成側碰的反例)也重現了橫穿側碰和極端貼車情況下的追撞。本輪兩種規則僅供桌面模擬。

重跑下節 717 項，另有[選取、時序與反例 20 項](REPLACEMENT.md#重現與授權)及[成對比較、偏移與減速 17 項](BOUNDS.md#重現與授權)。主環境分批 640 加 14 項，獨立 CPU 環境 100 項，共 754 項符合斷言。這些檢查包含重現碰撞，不能當成實車安全驗收。

## 橫穿預測與定位中斷

[橫穿預測重播](CROSSING.md)測試三個版本。108 組接近行人的重播按速度積分判定，原設定有 57 組接觸，延長預測後有 46 組，另要求連續確認則有 54 組。延長預測讓 12 組接觸消失，也新增了一組側面碰撞。[單框對照](CROSSING.md#第-111-組為何新增碰撞)重現車輛提早減速、車尾來不及通過行人的情況。兩個新版本最高接觸速度仍約 38 km/h，均不採用於實車。

[另 19 段影片](FORECAST.md)中，延長預測多出的 14 個短期命中全部來自相機幾乎靜止的兩段影片。[34 組額外減速對照](OTHER.md)中，連續確認讓相較原設定慢至少 0.5 km/h 的組數從 28 降到 14，但減速度達 2 m/s² 的組數仍由原設定的 6 組升為 8 組。對照缺少是否應煞車的標註。

[定位來源切換、跳點與抵達](ARRIVAL.md)比較四種方法，每種 840 組。候選檢查將過早清除目的地從 65 組降至 21 組，同時應清除卻保留的情況從 20 組升至 44 組。持續偏移 8 m 時無法辨別平行道路。新方法僅在離線導航引擎子類別測試。

重跑下節 644 項，另有[橫向速度及配對 26 項](FORECAST.md#重現與授權)、[連續確認及減速 17 項](OTHER.md#重現與授權)、[成對重播及反例 14 項](CROSSING.md#重現與授權)、[導航定位 16 項](ARRIVAL.md#重現與授權)。主環境 617 項加獨立 CPU 環境 100 項，共 717 項符合斷言，其中包含重現碰撞和誤刪的測試。這些結果不足以證明 FSD 功能對等或上路安全。

## 行人偵測與煞車反應時間

[108 組行人反應時間實驗](RESPONSE.md)以相同條件重現下節的 57 組接觸。用事後標註鎖定接觸對象，假設第一筆配對框送達時就能採用車輛模型最快的制動反應，有 38 組整段無接觸。等到該行人通過橫向預測篩選才反應，剩 22 組。若改成選到任一停讓位置便一律採取同一反應，原本沒有接觸的 51 組中有 4 組新增側面接觸。結果受位置重建影響，僅用於離線分析。

另將 2,764 條假設軌跡逐點與車輛模型比對。下節 623 項加上[反應曲線及配對檢查 21 項](RESPONSE.md#重現與授權)，合計 644 項符合斷言，包含重現碰撞的測試。尚無隨車移動的相機閉迴路、台灣獨立驗證資料或加裝模組的硬體驗證。

## 行人位置消失後的補速與起步

[逐步追查](REBOUND.md)發現，一次短暫行人警示後，規劃器可能低估車速並要求補速。[限制補速三秒](CRUISE.md)後，56 組單次警示與持續站人的合成案例仍全部接觸，與同樣有警示的原設定相比，44 組接觸速度降低、6 組升高。54 km/h 收到距相機 34 m 的位置時，扣除車頭及行人範圍只剩 32.2 m。兩種虛擬車即使採樂觀估計，至少也需要 34.96 或 41.40 m 才能停住。

[192 組錄影比較](RELEASE.md)中，三種偵測器輸入的 108 組在改動前後各有 57 組接觸，GPS 重評各有 59 組。三組接觸速度降低都涉及同一名行人。新增一次停住再起步，但按 GPS 位置判斷，停車前即已接觸行人。限制補速的做法僅保留在桌面實驗。

重跑前輪 569 項，另有[警示時序及後車 24 項](REBOUND.md#重現)、[補速與距離 23 項](CRUISE.md#重現)、[錄影與重新起步 7 項](RELEASE.md#重現與授權)，合計 623 項符合斷言。部分檢查要求重現已知碰撞及誤停。

## 重新檢查行人距離及最近間距

[距離重查實驗](RECHECK.md)在收到資料後最多三幀內，重新檢查原本超過 35 m 的行人位置。192 組錄影重播有 12 組用到重查。原本兩次以約 21 km/h 接觸的案例，按速度積分重建後沒有接觸，但一組 GPS 重評只剩 1.1 cm 間距，另一組則新增接觸。另有 26 次合成模擬，單次誤報會增加空路減速，同樣位置若一直有人仍未停住。這項改動預設關閉，僅限離線研究。

重跑前輪 537 項，另有[本輪 32 項檢查](RECHECK.md#重現與授權)，合計 569 項符合斷言，其中包括要求重現接觸及相反判斷的案例。

## 行人資料晚到與相機故障

[行人延遲實驗](LATENCY.md)將 64 組原設定各重播三種延遲，逐幀檢查虛擬 CAN。三套偵測輸入每種延遲共 36 組，增加 0.1 秒後，移動中接觸由 19 組增至 21 組。增加 0.3 秒時有 17 組，但仍有原本無接觸的案例新增接觸。相同的行人位置可能因晚到才進入 35 m 範圍，反而提早選定停讓位置。減速對照中超過或等於 2 m/s² 的組數從 4 增為 6，尚無誤煞真值。

[雙鏡頭內容比對](STEREO.md)另取三段影片測試。窄角持續落後三幀，方向及幀數都判對的次數由 118 提高到 354，分母為 417 個時點。兩路同時落後則全部未報。[局部遮擋檢查](TILES.md)可找出下半部全黑，卻也在低紋理對照誤報 28／30 次。[封包與監督測試](TIMING.md)顯示，若兩路舊畫面的時間和編號都改為當下值，配對與年齡檢查也有漏報。未把這些診斷接入行車控制。

重跑前輪 469 項，加上[時間與監督 19 項](TIMING.md#重現)、[分區 12 項](TILES.md#重現與授權)、[雙鏡頭 32 項](STEREO.md#重現與授權)、[行人延遲 5 項](LATENCY.md#重現與授權)，合計 537 項符合斷言，包含保留已知失敗的測試。

## 車道、車身範圍與鏡頭故障

[車道與車身測試](LANES.md)在 CPU 執行本分支的 ONNX，以 KITTI Road 289 張照片檢查道路，另針對其中 95 張的本車道標註評估靜態矩形。前方 20 m 的矩形越界從固定直行 23 張降至校正後首次估計的 17 張，仍有 1 張新增越界。不能用來推算實際車道保持、碰撞或誤煞。

[故障重播](DROPOUT.md)在 10 個片段中有 3 段雙黑畫面仍保有兩側高分。增加亮度檢查後辨識出小幅雜訊下的凍結，但漏掉所有單側延遲與局部遮擋。程式只做離線診斷，沒有更動行車控制。重跑下節 413 項，另執行[靜態影像 43 項](LANES.md#重現與授權)及[連續影像 13 項](DROPOUT.md#重現與授權)，共 469 項符合斷言，包含已知失敗。

## 錯過轉彎與導航重算

[導航提示修正](GUIDANCE.md)使用 KITTI 21 段真實定位搭配假想左右轉路線，修正前後各執行 168 次重播和 24 次合成對照。兩步路線每 42 組原有 25 組從未進入終點 25 m 就移除目的地，修正後未重現。重算從 2 組增加至 30 組，提示空窗也增加。沒有連接自動轉向，尚缺真實道路、路線服務及車機驗證。

本輪跑過 413 項回歸測試，全部符合斷言，其中包含要求保留碰撞、漏檢及誤判的測試。下方各節保留歷次測試組合與當輪數量，部分模組後續有增加測試。

<details>
<summary>重現本輪 413 項回歸測試</summary>

使用[已編譯的主開發環境](#重新執行)，需要本機 IPC 和測試用的本機伺服器。

```bash
(
  unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
  export OPENBLAS_NUM_THREADS=1
  python -m unittest \
    openpilot.tools.corolla_sil.{test_kitti_detect,test_kitti_labels,test_kitti_range,test_kitti_regionlets,test_range_replay,test_pedestrian_eval,test_video_alignment,test_video_eval,test_video_evidence,test_video_labels,test_video_masks,test_video_public,test_video_recovery,test_video_tracker,test_group_evidence,test_group_score,test_junction_evidence,test_yield_evidence,test_isolation,test_kitti_unmatched,test_range_evidence,test_ngsim,test_lane_intent,test_lane_change,test_traffic,test_traffic_intrusion,test_traffic_evidence} \
    openpilot.tools.corolla_sil.{test_navigation,test_junction_nav,test_signals,test_route_turns,test_pcs_overlap,test_pcs_events} \
    opendbc.safety.tests.test_corolla_pcs \
    openpilot.selfdrive.navigation.tests.test_navigation \
    openpilot.tools.corolla_sil.{test_kitti_stationary,test_kitti_tracks,test_kitti_occupancy,test_kitti_tracking_evidence,test_crowd,test_crowd_score,test_crowd_health,test_crowd_evidence} \
    openpilot.tools.corolla_sil.{test_kitti_band,test_kitti_motion,test_kitti_moving,test_moving_projection,test_moving_eval,test_moving_events,test_moving_extra,test_moving_evidence,test_moving_replay,test_moving_controls,test_moving_replay_evidence} \
    openpilot.tools.corolla_sil.{test_moving_gate,test_moving_attribution,test_light_data,test_light_color} \
    openpilot.tools.corolla_sil.{test_light_replay,test_moving_virtual_evidence,test_moving_camera_evidence} \
    openpilot.tools.corolla_sil.{test_light_similarity,test_moving_trace} \
    openpilot.tools.corolla_sil.test_moving_trace_evidence \
    openpilot.tools.corolla_sil.test_nav_missed
)
```

</details>

## 追查行人停讓位置與控制反應

[260 組逐步回查](TRACE.md)共核對 37,819 次判斷。延伸預測的 36 組有 20 組接觸行人，全部曾採用正確行人的界線。某次重啟後有 85 個 10 ms 樣本的規劃目標為負，虛擬車仍持續加速直至接觸。另跑 128 組擴大橫向篩選實驗，同一項調整在一個偵測器減少兩組接觸，在另一個新增一組。沒有改動實車煞車或重新起步。另以[相似背景分群](LIGHTS.md#排除背景相似的訓練照片)重評號誌照片，排除同群訓練照後，近鄰法仍有 3 至 4 張紅燈判綠。

## 移動影像辨識與重啟

[兩段原始影像重播](CAMERA.md)對 1,435 張連續畫面執行兩個模型。Faster R-CNN 搭配橫穿預測與 0.3 秒等待，508 個有人畫面都有警示，6 個片段與兩種車輛模型仍有 7／12 個條件接觸行人。加入虛擬車位置回授後，多等 0.9 秒讓同一路段的一組偵測輸入避開接觸，另一組卻新增接觸。影像、行人與其他車輛仍不回應虛擬車行動。

本輪執行 390 次行人縱向模擬，另有下方 24 次號誌模擬。前輪 322 項回歸加上[影像與停讓 32 項](CAMERA.md#重現與授權)、[燈色與停止線 17 項](LIGHTS.md#重現與授權)，共 371 項符合斷言，包含已知失敗的重現。這些是研究結果，不能作為上路依據。

## 裁切號誌辨色與紅燈越線

[燈色辨識測試](LIGHTS.md)使用 MIT 自駕課程的 1,484 張已裁切照片，在 297 張測試照比較三種方法。近鄰法將 4／181 張紅燈判為綠燈。改用一致性檢查後，有 8 張紅燈回報未知。在 24 次縱向模擬中，持續把紅燈誤判成綠燈會使兩種車輛模型都以近 30 km/h 闖紅燈。等待確認綠燈能處理部分未知情況，但也會讓無法確認的綠燈前出現誤停。照片沒有用來驗證車道對應、全景偵測或真實停止線。

## 移動鏡頭行人警示與煞停

[移動鏡頭重播](MOVING.md)用 KITTI 21 段共 8,008 幀的公開偵測檢查延遲、行人橫移及定位誤差。在同一組 735 個有人畫面，增加預測距離和時間後，漏警示由 12 幀降到 4 幀，額外警示由 180 幀增到 608 幀。這些警示可能提前，實際誤煞率仍未知。

桌面另跑 254 次縱向模擬。延伸預測並多保留 0.3 秒警示後，6 段路況搭配兩種車輛模型仍有 5／12 個條件接觸行人，另有一次前方仍有人時重啟。片段有重疊，影像不會隨虛擬車減速而改變。沿用下方 258 項回歸，追加[本輪 64 項檢查](MOVING.md#重現與授權)，共 322 項符合斷言，其中包含預期發生接觸的案例。

## 多人穿越與解除等待

[多人穿越實驗](CROWD.md)把同一時間出現的行人、漏檢和未配對輸出一起送入縱向模擬。兩段錄影的拍攝車幾乎靜止，虛擬車前進時影像不會跟著移動。用相同輸入分別測試單次誤報和真正的行人持續漏檢，縮短等待雖減輕空場誤煞，漏檢時兩種車輛模型都以約 30.2 km/h 接觸行人。沒有把任何策略接入實車。

本輪另跑 408 場桌面模擬。保留全部追蹤輸出並重新核對車頭前方目標的 32 場中，12 場移動中接觸行人，4 場停下後與行人軌跡重疊。故障對照另有 16 場在持續漏檢時全數接觸。沿用下方 204 項測試，追加[本輪 54 項](CROWD.md#重現與授權)共 258 項，包含核對反例及報表。

## 行人距離與相鄰車道車流

- [行人距離與煞停](RANGE.md)使用 KITTI 450 張車載影像。Faster R-CNN 在門檻 0.50 配對 2,042／3,105 個行人框。取兩段連續影片中 17 名行人的漏檢與定位誤差，分別移植到兩種車輛模型的合成路口，34 次橫越有 12 次接觸、8 次停到結束、14 次駛離。另選已知反例比較兩種行人速度估計，合併判斷仍有 2／20 次橫越接觸、18／20 次路邊停到結束。這組單人測試未納入未配對輸出。
- [相鄰車道車流](TRAFFIC.md)使用 US-101 482 組事件，各比較五種假設。即使使用其他車輛在錄影中的座標和身分做短期預測，仍有警示太晚和額外阻擋。沒有讓轉向控制器執行換道。

兩項研究共實際執行 480 場行人閉迴路模擬及 1,601 次虛擬換道訊號重播。兩種實驗分開進行，資料相同的輸入會共用運算。下列 204 項針對性回歸測試均符合斷言，包含預期重現接觸、誤停及延遲警示的測試。這組和第一輪的回歸範圍有重疊，不加總為功能通過數。

<details>
<summary>重跑這 204 項測試</summary>

使用下方已完成編譯的獨立開發環境，以 Bash 從儲存庫根目錄執行。需要本機 IPC 與導航測試用的本機伺服器。

```bash
(
  unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
  export OPENBLAS_NUM_THREADS=1
  python -m unittest \
  openpilot.tools.corolla_sil.{test_kitti_detect,test_kitti_labels,test_kitti_range,test_kitti_regionlets,test_range_replay,test_pedestrian_eval} \
  openpilot.tools.corolla_sil.{test_video_alignment,test_video_eval,test_video_evidence,test_video_labels,test_video_masks,test_video_public,test_video_recovery,test_video_tracker} \
  openpilot.tools.corolla_sil.{test_group_evidence,test_group_score,test_junction_evidence,test_yield_evidence,test_isolation,test_kitti_unmatched,test_range_evidence} \
  openpilot.tools.corolla_sil.{test_ngsim,test_lane_intent,test_lane_change,test_traffic,test_traffic_intrusion,test_traffic_evidence} \
  openpilot.tools.corolla_sil.{test_navigation,test_junction_nav,test_signals,test_route_turns,test_pcs_overlap,test_pcs_events} \
  opendbc.safety.tests.test_corolla_pcs openpilot.selfdrive.navigation.tests.test_navigation
)
```

</details>

## 實際執行的範圍

|能力|證據|仍缺少的證據|
|---|---|---|
|偵測行人|公開照片、[七段影片](VIDEO.md)逐框評分、[KITTI 車載影像的偵測、距離估計與煞停重播](RANGE.md)|C3X 的模型、鏡頭標定、距離與速度估計、台灣路口及雨夜資料|
|橫穿、停步、遮蔽|合成的行人位置、[固定視角多人錄影](CROWD.md)、[移動鏡頭的延遲警示](MOVING.md)、[依虛擬車位置重算停讓目標](CAMERA.md)、[追蹤資料晚到](LATENCY.md)、[重查與最近間距](RECHECK.md)、[失去位置後的補速](RELEASE.md)、[行人反應時間分析](RESPONSE.md)、[橫穿預測重播](CROSSING.md)、[額外減速對照](OTHER.md)與[停讓位置補回](BOUNDS.md)，經縱向規劃、控制、Toyota CAN、panda 與模擬車|沒有隨車移動的影像閉迴路或實際 PCS 制動，[後車模型](REBOUND.md#後車影響)僅按延遲車速追隨|
|跟車與停走|既有虛擬車、錄製前車軌跡、ACC_TYPE 1 和 2、低速退出反例、[靜止後起步](RELEASE.md#新增的重新起步)|模組對 CAN 的實際改寫、坡道溜車、煞車保持所需力量|
|導航|[錯過轉彎、保留目的地與重算](GUIDANCE.md)、[GPS 失效、來源切換與恢復](ARRIVAL.md)，另在桌面依提示選用模擬彎道|實機 C3X 介面、線上路徑服務及導航到操控的連接|
|轉彎|已知道路幾何，縱向閉迴路與離線運動學回授，測試導航距離偏移及轉向延遲|實車橫向回授、路線選擇、多車路權判斷、側向障礙物與輪胎側滑|
|車道辨識與保持|[車道與靜態車身範圍](LANES.md)，涵蓋投影偏差與單側估計|實車雙鏡頭校正、台灣道路標註、與轉向串接的影像閉迴路|
|故障降級|[相機中斷](DROPOUT.md)、[局部遮擋](TILES.md)、[雙鏡延遲](STEREO.md)、[訊息監督](TIMING.md)、[PCS](PCS.md)|兩路一起變舊、實機故障與控制降級及駕駛接管的整合驗證|
|換道意圖|虛擬 Toyota 訊框、路緣判斷、施力及[錄製車流的 482 個情境](TRAFFIC.md)|實車盲點訊號、駕駛監控、換道軌跡和實際轉向|
|號誌與停止線|[裁切燈具辨色](LIGHTS.md)、獨立紅綠燈時間表與合成觀測，量測越線及假想橫向交通接觸|全景偵測與追蹤號誌、對應車道、停止線定位、黃燈和路權|
|無保護轉彎、圓環、自主換道和停車|本輪無功能驗收證據|需逐項建立獨立場景和感知、決策、控制整合測試|

[第一輪整合回歸的 260 項明細](research/regression.csv)均符合斷言。原有 `LIMIT` 與 `WHATIF` 共七個案例在兩種車輛上都預期碰撞，包含漏看行人及低速退出。這 14 項的通過代表重現了碰撞。另跑過 5 項 Corolla PCS 安全測試、1 項請求重疊診斷與 2 項停車保持報表檢查，皆符合程式斷言。沒有同條件的 Tesla 參考輸出。不可把通過率換算成道路安全性或 FSD 達成率。

## ACC 與原廠緊急煞車

**後續[監督與故障實驗](PCS.md)接入了 `SelfdriveD.step()`，仍重現正加速請求與原廠緊急煞車訊號重疊。** 共 32 組測試，另發現警示延遲、短暫漏訊與繼電器故障時，單看接收端紀錄可能漏判風險。見[原始計分](research/pcs_faults.csv)。

第一輪以 36 km/h 起步、巡航目標 60 km/h，巡航已接合，模型未回報前車。於模擬第 3 秒至第 4 秒前，虛擬原廠相機回報 PCS 緊急煞車。Toyota CarState 解析出 `stockAeb`，兩種 ACC_TYPE 各有 **34/34** 筆新送出的 ACC 請求為正，峰值均為 **+1.997 m/s²**。只計算經過安全層並由虛擬車成功解碼的新訊框。解碼失敗或同一時刻重複傳送會中止測試，避免把沿用的舊指令當作新請求。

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

## 加裝全速域 ACC 的停走風險

[335 組成對結果](research/hold.csv)來自獨立的 `altis_sim`。每組各跑一次關閉與開啟輕度停車保持，共 670 次。測試包含 21 個人工場景、46 個錄製軌跡場景與 5 種車輛反應設定。兩種設定都模擬由 openpilot 控制縱向，`stock` 指這個測試器關閉輕度保持的基準，並未模擬加裝模組的韌體或原廠 ACC 控制器。這裡的接觸指車距小於等於零，接觸後不計分。相對速度為車速差，與行人表的本車速度定義不同。

|場景|關閉時接觸|開啟時接觸|接觸時相對速度範圍|
|---|---|---|---|
|前車從 70 km/h 緊急煞停|5/5|5/5|32.44 至 35.66 km/h|
|本車 80 km/h，85 m 前出現靜止車陣|5/5|5/5|9.80 至 18.52 km/h|
|其餘場景|0/325|0/325|無接觸|

前兩種場景本來就標記為 `beyond_acc`，兩種設定下各車的接觸相對速度一致，沒有模擬原廠 AEB 介入。尚無證據顯示輕度停車保持能改善這類風險。

- 兩邊都有起步延遲資料的 82 組中，開啟後平均早 0.270 秒、最多早 0.690 秒起步。使用每個場景的平均延遲做成對比較。
- 兩邊都有停止間距的 76 組中，最小停止間距平均縮短 0.045 m。最大縮短發生在 `quick_weak` 模型的 0 至 8 km/h 塞車場景，從 5.010 m 降至 4.513 m。兩種設定的全組最低停止間距均為 3.471 m。
- 這批結果無法回答真車是否能在坡上可靠保持、加裝模組是否會改寫請求、煞車實際會保持多久。起步較快也不能作為降低保持力的理由。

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

[只補小目標](research/small.csv)保留整張圖的所有候選框，四個分區只補入偵測框高度低於 100 像素的候選，再做非極大值抑制。仍需五次推論。原圖門檻 0.50 時，小目標漏檢與全分區方案相同，未配對框少 77 個，代價是總漏檢增加 9 個。這個條件是看過同一批照片的初步結果後才選的，需要用獨立的道路影片驗證。

|輸入|信心門檻|配對成功|漏檢|未配對偵測|小目標漏檢|
|---|---|---|---|---|---|
|原圖補小目標|0.25|414|9|193|3|
|原圖補小目標|0.50|387|36|78|7|
|原圖補小目標|0.75|339|84|33|7|
|亮度乘 0.25 補小目標|0.25|407|16|163|3|
|亮度乘 0.25 補小目標|0.50|378|45|67|7|
|亮度乘 0.25 補小目標|0.75|322|101|29|8|

## 行人橫穿

**新增[停車後誤起步與位置偏差測試](RESTART.md)。** 行人站在原地且追蹤中斷時，原本的離線追蹤假設曾讓模擬車從靜止起步並接觸行人。即使延長確認時間，錯誤位置若形成平滑的離開軌跡，仍可能誤判路徑已清空。此處模擬的是研究用追蹤器，沒有驗證車載感知或加裝模組。

**新增[廂型車遮蔽與辨識延遲實驗](OCCLUSION.md)。** 222 次閉迴路模擬分開量測首次可見、觀測交付、前方目標、減速指令與車輛反應。降低路邊誤煞的追蹤方案同時提高了接觸時速，未採用為預設。另修正邊界接觸的計分方式，下面原有的 102 項結果不變。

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

**新增[真實街景的行人追蹤與漏檢時間重播](VIDEO.md)。** 七段預覽影片共 5,316 幀，全圖偵測在 0.50 門檻只配對 9,908／112,297 個行人框。另以三段移動鏡頭比較局部放大，並將公車路口的漏檢時間套入桌面模擬。即使偵測總數相同，漏檢的時機仍會改變是否起步。此處沒有驗證行車影像到煞車的完整流程。

**新增[第二個行人與橫越機車](MULTI.md)。** 每種方法各 56 筆行人與對照評分。共用紀錄、分開追蹤及加入速度比對分別有 22、14 和 12 次接觸。兩人並排時，更長的配對時限可能讓車錯誤起步。另在 24 組機車模擬中發生 15 次接觸。部分案例提早預測能避開接觸，也會因誤報在空路停車。所有新規則只用於桌面測試。

**新增[路口讓行與轉向回授實驗](YIELD.md)。** 將延遲的合成位置送入路口模擬，記錄有反應後的停車、誤煞、再起步和首次接觸。另以八條既有速度軌跡測試橫向回授。位置準確時，回授修正了額外延遲造成的越線，位置偏移 40 公分時仍會越線。這些工具沒有在車上執行。

**新增[導航、燈號與轉彎整合測試](JUNCTION.md)。** 168 組合成路口情境分別計算紅燈越線、方向錯誤、停等與車身越界。要求確認綠燈與方向後，起初紅燈的 20 組中仍有 8 組闖紅燈。另在相同軌跡上評估橫向來車及行人的交會風險。放慢入彎雖降低最高接觸速度，但部分時刻的接觸次數上升。這些假想目標沒有輸入感知系統。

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

[US-101 車流重播](TRAFFIC.md)以相鄰車流模擬盲點警示，測了 308 個實際換道與 174 個直行時的假想換道。在後一組，施力後兩秒內鄰車縱向淨距不超過 2 m 仍提出換道請求的情境，當前車距判斷有 16 次，加入縱向預測有 2 次，再加橫向預測有 1 次。橫向預測也使前一組淨距超過 2 m 的額外阻擋從 10 增至 44。此處沒有測量實車車身路徑或碰撞率。

4 項回歸測試涵蓋預設的駕駛施力確認、方向、盲點訊號、低速、踩煞車與每次打燈只觸發一次等條件。另用 `probe_coverage_gaps` 檢查以下風險。這些結果只描述規劃意圖，沒有執行方向盤操作。

- 假設車速 60 km/h，啟用選配的 0.5 秒模式及路緣檢查，但模擬車沒有 BSM 盲點偵測。左外側標線缺失且路緣不確定時，打方向燈後 0.55 秒仍出現左換道請求。
- 已開始換道後才出現鄰車盲點訊號，下一幀換道請求仍在。開始前有阻擋條件，無法據此保證中途會取消或避讓。
- 有盲點偵測且未警示時，若從打燈當下才觀測到左側路緣，0.55 秒出現左換道請求，0.95 秒路緣阻擋訊號才生效，1.5 秒時請求仍在。若提前 1.25 秒持續觀測到該路緣，則未出現請求。

## 模擬器的重現性

一次 221 項回歸中有 1 項失敗。車速從 80 km/h 降至 60 km/h，接著進入半徑 60 m 且有車排隊的彎道，模擬車在 400 m 標誌位置仍有 73.2 km/h，超過原測試的 62.5 km/h 上限。

另外測量模擬初始設定是否已經寫入。原本非同步寫入速限模式、資料來源與公制選項後立即用另一個讀取器查詢，60 次都沒有讀齊。改為等候寫入完成，60 次都讀齊，並在模擬中止時恢復設定。模擬地圖資料的時間戳以模擬時鐘計算，避免受電腦執行速度影響。修正後重跑該案例和相關測試共 15 項都通過。原有斷言與車輛控制限制均未放寬。這項結果不能排除其他時間或執行順序問題。

## 重新執行

在獨立的 Linux 開發機上以 Python 3.12 執行。模擬只需要最小編譯和指定子模組。測試需要本機 IPC，導航測試使用本地測試伺服器。停車保持報表的兩項測試在整合回歸後加入並分開執行，所以下方合併重跑會再包含這兩項。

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
python -m openpilot.tools.corolla_sil.pcs_faults > /tmp/pcs_faults.csv
python -m unittest openpilot.tools.corolla_sil.test_lane_change.TestCorollaLaneChange.probe_coverage_gaps
python -m openpilot.tools.corolla_sil.crossing --csv /tmp/crossing.csv
python -m openpilot.tools.corolla_sil.tracking_noise > /tmp/tracks.csv
python -m openpilot.tools.corolla_sil.tracking_noise --closed-loop > /tmp/noise.csv
python -m openpilot.tools.corolla_sil.signals > /tmp/signals.csv
python -m openpilot.tools.corolla_sil.route_turns > /tmp/turns.csv
python openpilot/tools/corolla_sim/run.py --json /tmp/corolla.json
python -m openpilot.tools.corolla_sim.export /tmp/corolla.json /tmp/altis-research
python -m openpilot.sunnypilot.tools.altis_sim.run --config stock light_hold --plants all --json /tmp/hold.json
python -m openpilot.sunnypilot.tools.altis_sim.compare_hold /tmp/hold.json /tmp/hold.csv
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
/tmp/ped-eval/bin/python openpilot/tools/corolla_sil/pedestrian_eval.py /tmp/PennFudanPed.zip /tmp/ssdlite.pth --small-tiles --csv /tmp/small.csv
```
