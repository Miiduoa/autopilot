# 兩欄倒數對調，能用較早的截止時間避免晚起步嗎？

[上輪](TURN_PAIRING.md)即使同時檢查左箭頭、直行箭頭、兩欄數字，仍會被整列數字左右對調騙過。本輪要求兩個可能的行向都留有越線時間。**24 組對調的黃燈越線從兩基準的 8、16 次降到 0，各有 4 次抵達、20 次交接。** 在畫面相同、左轉時間其實更長的對照中，抵達也從 24、17 次降到 4。

[桌面重播](../../openpilot/tools/corolla_sil/turn_permutation.py)沿用 RouteEngine、合成定位、固定路口、虛擬速度佇列及原有所有否決，沒有連接實車、C3X 或外部服務。以下「越線」指車頭通過由世界幾何定義的入彎線，評分時與控制使用的估計位置分開。

## 一樣的觀測，兩個可能的路口

設轉綠後較短的綠燈時間為 S。入彎方向一律左轉，僅對左轉實際燈色計分。直行時相只生成倒數，沒有模擬直行車隊。近端兩欄中心相距 28 像素，兩種定位設定交換排列。原始合成圖有三支方向箭頭及對應的兩位七段數字。

- `cross` 重播上輪錯配。左轉實際持續 S 秒，直行 S+3 秒。廣播誤用直行倒數，局部語意也只把直行數字報成左轉，且位置報到真正的左箭頭。影像兩欄數字又對調，所以左箭頭下的數字、廣播及語意值全都一致。
- `twin` 讓左轉實際持續 S+3 秒，直行 S 秒。廣播及左轉數字都正確，語意端只報左轉欄。兩組都保留較遠路口的左轉干擾欄，截止於 S+5 秒。兩種配置的近端箭頭與數字、回報位置、廣播及遠端干擾完全可以相同。在左轉燈色分歧前，單憑這些觀測無從判定哪一欄讀對。
- 另在 S = 2.5 秒時，把直行箭頭下方的數字誤換為遠端倒數。`mask=all` 代表全程誤換，`12/15/21/24` 從轉綠後 1.2、1.5、2.1、2.4 秒起第一次擷取才恢復。差異只改影像數字，不改真實時相。

## 保留所有否決，多算一個截止下界

倒數影像從 0.1 秒開始每 0.3 秒擷取、延遲 0.2 秒，僅使用已送達的兩幀，最新幀年齡須為 0.2 至 0.4 秒。廣播每 0.2 秒擷取、延遲 0.3 秒。模擬器負責產生數字，決策端看不到情境、正確欄位或未來的實際換燈時刻。

在時刻 t 讀到 n，整秒數向上取整，截止時間須在 `(t+n−1, t+n]`。每欄分別對兩幀取交集，再取兩欄中較早的下界。任一交集為空時否決。這個假設涵蓋兩幀間固定的欄位對調，沒有涵蓋兩欄都讀錯或計畫臨時改變。

|規則|停後起步|起步後，距估計入彎線仍大於 1 m|
|---|---|---|
|`prior`|原 `unique`|原複核|
|`launch`|原條件加兩欄下界|原複核|
|`watch`|同 `launch`|繼續以兩欄下界否決|

下界須嚴格晚於原模型在 0.4 秒佇列、2 m/s² 加減速限制、位置誤差及原目標速度下估計的越線時刻。`padding` 在停後起步時再加原有 0.7 秒餘量。`settle` 先等原廣播截止值穩定 1 秒。起步後不追加餘量，保留原截止檢查。判斷與虛擬運動按 0.1 秒更新，實際越線時間依速度在步內插值。

## 何時避免了晚起步，何時只是擋住正常行程

兩種速度 3、4 m/s 和兩種定位 `clean`、`later`，各跑空路上的 S = 2.25、2.50、2.75、3、3.25、6 秒。下表每列 24 組，鄰欄沒有被遠端數字取代。每格依序為 **抵達／交接／黃燈越線／撤銷後綠燈越線**。

|行向與基準|prior|launch|watch|
|---|---:|---:|---:|
|cross，padding|16／0／8／0|4／20／0／0|4／20／0／0|
|cross，settle|4／4／16／0|4／20／0／0|4／20／0／0|
|twin，padding|24／0／0／0|4／20／0／0|4／20／0／0|
|twin，settle|17／4／0／3|4／20／0／0|4／20／0／0|

兩個新增規則只保留 S = 6 秒的抵達。其餘 20 組都沒有發出停後放行。例如 `cross` 的 `padding` 在 S = 3.25 秒時可以按原軌跡在綠燈越線，較早的整秒下界、線位誤差與額外餘量仍會造成誤擋。

例如 4 m/s、`later`、`settle`、S = 2.50 秒。14.25 秒轉綠，15.9 秒原判斷即將放行。兩個情境的廣播、兩張原圖、語意回報、已收到的燈色、路口位置和虛擬運動狀態在這一刻都一樣。[測試](../../openpilot/tools/corolla_sil/test_turn_permutation.py)直接擷取並核對了這些輸入。

- 15.4 與 15.7 秒的鄰欄皆顯示 2。兩幀相容的截止時間在 `(16.7, 17.4]`。16.7 秒早於預計越線的 18 秒，兩組都被否決。
- 沿用原判斷會在 17.1 秒因鄰欄歸零撤銷，17.762 秒越線並停在線後 0.88 m。`cross` 的左轉綠燈已在 16.75 秒結束，`twin` 的左轉則可持續到 19.75 秒。相同運動分別記為黃燈越線和撤銷後綠燈越線。

## 兩欄都偏長，何時恢復才來得及

S = 2.5 秒，加入全程誤換及 4 個恢復時刻，每列共 20 組。順序同上。

|行向與基準|prior|launch|watch|
|---|---:|---:|---:|
|cross，padding|0／0／20／0|0／0／20／0|0／4／16／0|
|cross，settle|0／0／20／0|0／4／16／0|0／12／8／0|
|twin，padding|20／0／0／0|20／0／0／0|13／4／0／3|
|twin，settle|8／0／0／12|7／4／0／9|5／12／0／3|

- 全程誤換時，真正短的倒數已不在兩個候選欄位中。兩基準三法在 `cross` 各 4 組全數黃燈越線，`twin` 則各 4 組全數抵達。在起步後繼續複核也無法從一致的長倒數推回短時相。
- `cross` 的 `watch` 在 `padding` 只有第 1.2 秒恢復的 4 組避免了黃燈越線。`settle` 在第 1.2、1.5、2.1 秒恢復的各 4 組皆能交接，延到 2.4 秒仍各車越線。這些數字僅描述所測的離散時刻。
- 例如 4 m/s、`later`、`padding` 在 15 秒放行。若從轉綠後 1.2 秒起恢復，15.9 秒收到與前幀不相容的讀值並撤銷，停在線前 0.38 m。延後到 1.5 秒才恢復，16.2 秒撤銷，16.862 秒越線，最後停在線後 0.88 m。`twin` 此時仍為綠燈，原本可抵達。這個恢復時刻的 4 組 `twin` 中，**3 組新增撤銷後綠燈越線**。

## 原有故障、分母及限制

正常組包含行進中綠燈與停後長綠、兩速度、兩定位、9 個對向車抵達時刻及空路，共 80 組。兩基準三法各保留 8 次抵達、72 次交接。原有長綠空路數字暗一幀也未改善。`padding` 在轉綠後 1.5 秒遮蔽時，4 組中仍有 3 組撤銷後綠燈越線，`settle` 在 2.4 秒遮蔽時結果相同。

[逐次結果](research/turn_permutation.csv)每種組合含 80 組正常、48 組對調與相同觀測的對照、40 組鄰欄受干擾及 8 組數字遮蔽，共 176 組。兩基準三法合計 1,056 次重播。測試核對 224 條原有基準與[上輪逐次結果](research/turn_pairing.csv)的共同欄位。各法共用場景，這些重播無法作為獨立道路樣本。

- `group` 為 `ok` 正常、`cross` 對調、`twin` 較長左轉或 `early/late` 原有遮蔽。`scene` 在配對組代表 S，`brief` 為 2.25 秒，`cut250` 至 `cut325` 的數字單位為 0.01 秒，`long` 為 6 秒。`offset` 留空為空路，有值為原單輛對向車到達偏移秒數。
- `first_s/need_s/lower_s` 記原條件首次允許檢查的時刻、該次所需截止與兩欄較早下界，均為模擬起點後的秒數。無該次檢查或下界不成立時留空。`prior` 只記錄，不據此否決。`notice_s/notice` 是首次影像保留或否決，`short` 表示餘裕不足，`jump` 在本輪計分中為讀值區間衝突。
- `release_s` 記最近一次停後放行，`withdraw_s/cause` 為撤銷時刻及原因。`entry_s/color` 是實際越線時刻與燈色，黃燈 2 秒。`margin_m` 記線前停妥餘量，`past_m` 記越線後保留原佇列及最後要求至停住的線後距離。抵達需完成路線且距目的地不超過 5 m。停妥等候 6 秒仍無法放行則要求交接，沒有模擬接手。
- 沒有觀測到車身相交。所有故障新增組都在空路上，只有正常組含單一 8 m/s 對向車。合成固定字型、共用時鐘、方向位置、道路幾何及有倒數的號誌皆屬假設，不能用於推估現實行車安全或故障機率。

## 重現

從[已編譯桌面環境](RESEARCH.md#重新執行)根目錄執行。

```bash
(
  set -e
  source .venv/bin/activate
  unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
  out=$(mktemp -d)
  cpu=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
  taskset -c "$cpu" python -m openpilot.tools.corolla_sil.turn_permutation --csv "$out/turn_permutation.csv"
  cmp docs/altis/research/turn_permutation.csv "$out/turn_permutation.csv"
  taskset -c "$cpu" python -m unittest openpilot.tools.corolla_sil.{test_turn_permutation,test_turn_pairing,test_turn_direction,test_turn_agreement,test_turn_remaining,test_turn_commit,test_turn_visibility,test_turn_clearance,test_turn_yellow,test_turn_signal,test_turn_sequence,test_turn_landmark,test_turn_reroute,test_turn_fault,test_junction_nav,test_navigation,test_nav_missed}
  taskset -c "$cpu" ruff check openpilot/tools/corolla_sil/{,test_}turn_permutation.py
  taskset -c "$cpu" ty check openpilot/tools/corolla_sil/{,test_}turn_permutation.py
)
```
