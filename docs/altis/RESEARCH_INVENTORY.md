# 離線回歸測試範圍

[研究總表](RESEARCH.md)列出各項實驗，這裡列出如何核對用來回歸的測試清單。**測試通過只表示符合程式內的斷言。** 有些斷言要求重現接觸、誤煞、提示偏差、來不及退出等已知問題。針對結果表的測試也不等於重跑了產生該表的全部行程。

## 每次由原始碼列出清單

[清單程式](../../openpilot/tools/corolla_sil/research_inventory.py)從 `openpilot/tools/corolla_sil` 讀出每個頂層 `test_*.py`，依執行環境和工作量分組。新增檔案預設歸入 core。另加上兩個指定的導航與 PCS 測試模組。若分組重複或列入的檔案不在就報錯。[清單測試](../../openpilot/tools/corolla_sil/test_research_inventory.py)會比較所有檔名及實際分組的聯集和總數，並用暫存目錄確認不會在列清單時執行模組。

這份清單不涵蓋整個 openpilot、sunnypilot 或外部依賴的測試。只會列模組，實際執行依 unittest 的發現規則。手動探查、重新生成 CSV、實景推論與外部資料下載需另依各篇文件執行。

|分組|第 41 輪模組數|範圍|
|---|---:|---|
|core|228|226 個本目錄模組，另加 `openpilot.selfdrive.navigation.tests.test_navigation` 與 `opendbc.safety.tests.test_corolla_pcs`|
|extended|21|先前分批清單漏列的桌面行人、遮蔽、機車、路口、PCS、重啟和追蹤等測試|
|vision|17|使用另一套 Python 與 CPU 推論套件的車道、雙目、遮擋及影像檢查|
|long|3|Corolla 完整情境及 ACC 對照、合成行車日誌檢查、地圖資料中斷|

## 執行

在[已完成建置的獨立 Linux 開發環境](RESEARCH.md#重新執行)使用 Bash。需要本機 IPC，導航測試另有本機測試伺服器。部分測試會清理暫存日誌，請使用無個人資料的獨立環境。以下從儲存庫根目錄執行，會列出清單並執行所有分組，包含耗時的整組 long。CPU 環境使用[車道試驗](LANES.md#重現與授權)的版本。

```bash
(
  set -e
  source .venv/bin/activate
  unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  p=openpilot.tools.corolla_sil
  tmp=$(mktemp -d)
  python -m "$p.research_inventory" counts
  for group in core extended vision long; do
    python -m "$p.research_inventory" "$group" > "$tmp/$group"
    test -s "$tmp/$group"
  done
  uv venv --python 3.12 "$tmp/env"
  cpu="$tmp/env/bin/python"
  uv pip install --python "$cpu" --only-binary=:all: onnxruntime==1.22.1 opencv-python-headless==4.11.0.86 numpy==2.2.6 pillow==11.3.0
  for group in core extended vision long; do
    mapfile -t tests < "$tmp/$group"
    exe=python
    if [ "$group" = vision ]; then exe="$cpu"; fi
    "$exe" -m unittest "${tests[@]}"
  done
)
```

## 第 44 輪實際執行範圍

|分組|模組數|符合斷言的項目|
|---|---:|---:|
|core|252|2,021|
|extended|21|160|
|vision|17|100|
|long|3|145|
|合計|293|2,426|

這輪的 core 先跑上輪 247 個模組，再以含新測試的 251 個模組重跑，共 2,008 項。另跑 `test_crossing_restore_evidence` 的 13 項核對報表、時間與接觸位置。對照目錄列出的完整清單，重複執行只計一次。新增的五個模組涵蓋[車角測距中斷](CROSSING_RESTORE.md)的處理與結果、[雙幀誤報的後車反應](CONFIRM_FOLLOW.md)、[圓環抵達](CIRCLE_ARRIVAL.md)與[雙目影像丟包](PARALLAX_STRESS.md)。

extended、vision 各跑全組。long 沿用下節第 43 輪的篩選與分組，先跑 42 項，另四組各 26、26、26、25 項。將執行紀錄逐筆比對本輪 `unittest` 列出的完整識別名稱，無重複且無遺漏，包含 109 項車輛情境、32 項合成日誌、4 項地圖失訊。測試啟動時有 CAN 解析器缺訊提示，不能據此推論實車或模組線路健康。行人試驗另查核[虛擬車輛控制狀態](../../openpilot/tools/corolla_sil/crowd.py)，接觸由獨立車身幾何計分。

## 第 43 輪實際執行範圍

|分組|模組數|符合斷言的項目|
|---|---:|---:|
|core|247|1,966|
|extended|21|160|
|vision|17|100|
|long|3|145|
|合計|288|2,371|

核心先跑前輪 237 個模組共 1,852 項，再跑本輪新增的 10 個模組共 114 項。以第 42 輪提交的測試檔案、兩個外部模組與本輪完整清單核對。新增模組含[車身與行人](CROSSING_PASSAGE.md)、[近距離減速後車反應](PACE_FOLLOW.md)、[過線後誤停](PASSAGE_FOLLOW.md)、[雙目估距](PARALLAX_RETURN.md)、[圓環](CIRCLE_MISSED.md)及[重算失敗](CIRCLE_FALLBACK.md)。部分重複跑過的項目只計一次。延伸與影像各跑全組。

長時間組先按下列條件檢驗行人、跟停、限速、PCM 及地圖故障等 42 項。另用 `unittest` 完整項目名稱排除先跑的 42 項，依原來順序輪流分給四個程序各 26、26、26、25 項。逐筆核對執行紀錄與完整清單。車輛情境 109 項、合成日誌 32 項及地圖失訊 4 項。不同分組中的測試可使用相同的模擬情境，測試數不能當成獨立里程。

```bash
(
  set -e
  source .venv/bin/activate
  unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  python -m unittest -v -k _person_ -k _LIMIT_ -k _WHATIF_ -k _pcm_ -k _relay_fault_ -k _camera_messages_swallowed -k test_map_dropout -k _CORE_stop_and_go_queue_ -k _CORE_held_at_a_red_light_ -k _CORE_limit_drops_to_60_ openpilot.tools.corolla_sil.{test_corolla_sil,test_drive_check,test_map_dropout}
)
```

以上只重跑第一批 42 項。全組重現方式見前文。已知漏看行人、錯失煞車時機或 PCM 低速退出造成的碰撞仍是預期反例。實驗中的行人框、匿名回波與虛擬跟車模型都無法驗證這台 Altis 的實際安全性。

## 第 42 輪實際執行範圍

|分組|模組數|符合斷言的項目|
|---|---:|---:|
|core|237|1,852|
|extended|21|160|
|vision|17|100|
|long|3|145|
|合計|278|2,257|

先執行上一輪 228 個核心模組的 1,762 項，另有本輪 9 個核心模組共 90 項。把兩份實際執行清單與本輪 `core` 模組集合比對，無重複或遺漏。新測試涵蓋[再起步與延後橫穿](CROSSING_PACE.md)、[後車延伸追蹤](INWARD_TAIL.md)、[雙目估距分歧](PARALLAX_CONFLICT.md)、[地圖失訊](MAP_EXPIRY.md)與[圓環出口](NAV_CIRCLE.md)。這些模組也查驗已存檔的數字。部分測試會故意要求重現車側接觸或漏報，重跑的個別模組未再累計。

`extended` 及 `vision` 各跑全組。`long` 本輪使用儲存庫的測試執行器分給兩個工作程序，包含[車輛情境](../../openpilot/tools/corolla_sil/test_corolla_sil.py) 109 項、[行車日誌](../../openpilot/tools/corolla_sil/test_drive_check.py) 32 項與[地圖失訊](../../openpilot/tools/corolla_sil/test_map_dropout.py) 4 項。共 145 項符合斷言，包含上一輪未重跑的 135 項。

```bash
(
  set -e
  source .venv/bin/activate
  unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  python -u tools/test_runner.py -j2 -v openpilot/tools/corolla_sil/test_{corolla_sil,drive_check,map_dropout}.py
)
```

符合斷言的總數不能當作已驗證的道路情境數。本輪另有圓環提示重播、限速變化的閉迴路重播、車尾通過時間分析與實景像素重算，各自的分母及資料重用方式見上方報告。

## 第 41 輪實際執行範圍

這輪長時間組別先執行全套地圖失訊及下列六項。保留原有速限、煞車、巡航退出和安全限制。第二個 ACC 測試依照合成情境在前車輸入裡提供行人位置，不測試影像辨識。測試全速域旗標相同或巡航退出後的日誌，不能代替加裝模組在接線上的量測。

```bash
(
  set -e
  source .venv/bin/activate
  unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  python -m unittest openpilot.tools.corolla_sil.test_map_dropout
  python -m unittest -v \
  openpilot.tools.corolla_sil.test_corolla_sil.TestCorollaSim.test_scenario_56_CORE_limit_drops_to_60_then_a_loop_of_60_m_radius_with_a_queue_in_it_nominal \
  openpilot.tools.corolla_sil.test_corolla_sil.TestCorollaSim.test_scenario_57_CORE_limit_drops_to_60_then_a_loop_of_60_m_radius_with_a_queue_in_it_pessimistic \
  openpilot.tools.corolla_sil.test_corolla_sil.TestCorollaSim.test_acc_type_makes_no_difference_0_lead_brakes_to_a_stop_from_60_at_2_5_m_s_2 \
  openpilot.tools.corolla_sil.test_corolla_sil.TestCorollaSim.test_acc_type_makes_no_difference_13_person_steps_out_30_m_ahead_at_30 \
  openpilot.tools.corolla_sil.test_drive_check.TestDriveCheck.test_pcm_gives_up_at_low_speed \
  openpilot.tools.corolla_sil.test_drive_check.TestDriveCheck.test_pcm_locks_out_although_camera_says_full_speed_range
)
```

- `extended` 首次執行 158 項，156 項通過，另有兩項導航距離斷言仍沿用舊公式。往北偏 6 m 時，預期約 11.442 m，收到 12 m。再向後偏 0.5 m 時，原斷言預期約 12 m，收到 12.5 m。[路口重播](JUNCTION.md#改用導航距離決定轉彎位置)先獨立檢查東向進度及端點，再與實際訊息和舊公式分開核對。沒有調寬容許誤差來消除失敗，原歷史表仍可重建。 第二次整批 159 項通過。執行期間另加入完整 72 列核對，單獨執行距離模組 6 項通過，扣除重複 5 項後共 160 項。另跑的 289 項導航相關測試也有重疊，未重複計入。
- [速限地圖中斷](../../openpilot/tools/corolla_sil/test_map_dropout.py)測試兩種模擬車、兩種速限模式，四項都符合斷言。第 2 秒至第 24 秒前停止更新，最後一筆地圖時間戳留在第 1 秒。輔助調速模式下，通過 500 m 的 80 km/h 標誌時，正常資料組車速不超過 82.5 km/h。失訊組在兩套模型都超過 88 km/h，恢復後才降到接近 80 km/h。資訊顯示模式即使速限資訊不同，PCM 命令仍逐筆相同。
- [車輛情境](../../openpilot/tools/corolla_sil/test_corolla_sil.py)中，限速降低、彎道、排隊同時出現的兩種模型這次都符合原斷言。前車從 60 km/h 煞停與 30 km/h 時前方 30 m 出現行人的兩項對照各用 `ACC_TYPE` 1、2 跑一次。兩種旗標的命令與車速逐筆相同。
- [合成行車日誌](../../openpilot/tools/corolla_sil/test_drive_check.py)另兩項故意讓低速鎖定生效。回報全速域卻鎖定時，檢查器能標出巡航故障，未進入巡航。回報非全速域的減速情境中，檢查器能指出一次自行解除。這些失敗保留為測試預期結果。

這次長時間組共有 10 項符合斷言，尚未重跑其餘 135 項（情境模組 109 項中跑 4 項、日誌模組 32 項中跑 2 項）。各篇報告中完整閉迴路或影像重算的次數另外列出。

- `core` 先執行 223 個模組的 1,718 項，接著另外 5 個模組 44 項，共 1,762 項。確認兩批沒有重疊且合起來與清單完全相符。`vision` 另執行 100 項。
- 合計 1,762 + 160 + 100 + 10 = **2,032 項不同的檢查符合斷言**。這是本輪實測範圍，並非所有操作、路況或感測器均已驗證。
