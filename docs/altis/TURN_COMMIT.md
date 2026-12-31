# 左轉放行後，最後何時還能停在線前？

**只靠第一筆來車回報提早撤銷，原本 3 次綠燈越線仍全部發生。** 在最後仍可停妥的時刻核對視距，能將三次都改為停住交接。代價很高，固定 48 m 視距時，連空路也全數交接。

[桌面程式](../../openpilot/tools/corolla_sil/turn_commit.py)重跑[前輪](TURN_VISIBILITY.md) 80 組，在模擬器內接收原 RouteEngine 的導航提示，另加只用當下和過往資料的判斷。只用模擬量測和虛擬車身，沒有接上實車、C3X 或駕駛控制程式。

## 先看原本的三次失敗

表內初速都是 4 m/s。配對的對向車在相同時刻經過路口中心。線後距離沿原彎道量到實際停住為止。判斷程式無法取得真實入彎線位置或車身相交結果。

|定位、時相、對向車偏移秒|原撤銷秒|原線後 m|單筆撤銷秒|單筆線後 m|視距撤銷秒|視距不足 m|終停線前 m|
|---|---:|---:|---:|---:|---:|---:|---:|
|clean rolling 6.5|12.9|2.48|12.7|1.12|12.3|12.215|1.12|
|later rolling 4.5|10.9|2.48|10.7|1.12|10.4|14.715|0.62|
|later long 6.5|16.3|1.92|16.1|0.88|15.7|11.775|0.72|

三例第一次能得到新目標的時間已晚於煞停期限。第一例在 12.3 秒下達停止要求，保留 0.4 秒已排入的速度要求，再以每秒 2 m/s 的速率降至停車，距保守估計線還有 0.22 m。若再送一次行進要求、0.1 秒後才要求停車，就會超出估計線 0.28 m。這兩個估計都用局部路口中心減去 5 m 轉彎半徑和 0.5 m 位置誤差餘量，與實際入彎線有差異。

## 方法與計分

沿用[路口幾何與評分](TURN_CLEARANCE.md)，對向車恆速 8 m/s，車身接觸優先於其他結局。黃燈才入彎另計過晚，即使也曾經撤銷。綠燈時撤銷後仍越線記為 `overrun`。停妥後 6 秒未能放行才記為交接，只有在綠燈獲准越線且走到終點 5 m 內才記抵達。全部配置保留原燈號判斷、停妥後須有兩筆新綠燈量測的要求、兩筆對向車複核和原煞停模型。

- `follow` 重現上輪刻意低估對向車上限為 6 m/s 的情境。放行後直到距估計線剩 1 m，持續以 5 Hz 擷取，延遲 0.3 秒。兩次量測推算可能衝突時撤銷並保留警示 1 秒。
- `single` 加上新目標首筆警示。前一幀無車，下一幀有車，最新擷取距今 0.3 至 0.4 秒且不能排除仍在路口中心上游或其後 5 m 內，就先撤銷。
- `early` 放行前直接將視距估算的速度上限提高到 10 m/s，放行後沿用兩筆複核。
- `guard` 在原判斷上另算停止餘量。若多送一筆行進要求就將越過保守估計線，當下以 10 m/s 重查視距。取已送達兩筆中的舊視距再扣 0.5 m，沿用上輪的佇列預測到車尾離開對向車道。回報不足或缺失就要求停止，補足視距後仍須滿足其他放行條件。若核對足夠，該次放行不重做這項檢查。
- `reserve` 同時加入 `single` 與 `guard`。看到假陽性結果後，再測 `timed`，只在估計當下仍能停妥時新增單筆撤銷。所有原有的兩筆警示仍然有效，即使已經太晚。

## 相同路況配對

兩種初速 3、4 m/s，`clean`、`later` 兩種定位與地圖配置，行進綠燈 `rolling`、停後長綠 `long`，形成 8 條行程。每條加入[原九種到達時刻](TURN_CLEARANCE.md#路況與分母)，另跑空路。視距設定如下。

- `fixed` 保持 48 m。`open` 在行駛里程達 40 m 時由 48 恢復為 84 m。`high` 實際只有 48 m 卻回報 84 m。每種都測 72 組來車和 8 組空路。
- `clear` 是 84 m 的 8 組空路。`blink` 在相同空路里程達 40.2 m 後首次擷取時，注入一筆位於車頭前 20 m 的假車。以擷取時里程觸發，未查詢放行或越線結果。
- 可視距離與車輛量測都由模擬器產生，非影像推算。視距回報加入 −0.5、0、+0.5、0 m 的循環誤差，取已送達的資料。真實對向車位置、通過時刻與真實燈色只用於生成感測或評分。
- 每法共 256 組。[主表](research/turn_commit.csv)五法逐組列出，[追加表](research/turn_commit_timed.csv)依視距、速度、時相及有無來車彙總。六法共執行 1,536 次，重用路線、相位與對向車軌跡，不能視為獨立實測樣本。全部皆未測得車身相交。

下表只計來車，每格依序列出 **抵達／停車交接／撤銷後仍在綠燈越線／過晚**，分母均為 72。

|方案|固定 48 m|視野恢復|視距高估|
|---|---:|---:|---:|
|follow|15／52／3／2|11／51／7／3|29／33／7／3|
|single|15／52／3／2|8／54／7／3|29／34／6／3|
|early|0／72／0／0|7／60／2／3|29／33／7／3|
|guard|0／72／0／0|7／60／2／3|29／33／7／3|
|reserve|0／72／0／0|6／63／0／3|29／34／6／3|
|timed|0／72／0／0|6／63／0／3|29／33／7／3|

**視野恢復時**，`reserve` 把 `follow` 的 7 次綠燈越線和 5 次原本抵達都改成停住交接，3 次過晚完全保留。單獨使用 `single` 的綠燈越線總數同為 7，實際有 2 次改成交接，另有 2 次原抵達改為越線。這批資料中 `guard` 與 `early` 的結果分布相同，無法推論等到最後一刻較好。

**空路代價**，固定 48 m 時 `follow` 4 抵達、4 交接，`timed` 8 次全交接。視野恢復時，原有 6 抵達、1 交接、1 過晚變成 4 抵達、2 交接、2 過晚。4 m/s、later、rolling 在 10.4 秒撤銷，停在線前 0.62 m，等到 12.7 秒再次放行，13.887 秒才越線，已超過 13.75 秒的綠燈截止時間。即使先停妥，起步後仍可能趕不上剩餘綠燈。

**假車與漏掉的機會**，`clear` 的 8 組空路所有方法皆抵達。`blink` 讓 `single`、`reserve` 各新增 4 次綠燈越線，全部發生在行進放行，其餘方法仍各有 8 次抵達。但 `timed` 也會錯過仍有機會煞住的真車。視距高估、3 m/s、clean、rolling、偏移 5.5 秒，15.3 秒首筆警示時估計停止餘量為 −0.32 m，`reserve` 立即撤銷，實際停在線前 0.13 m。`timed` 到 15.5 秒才依原兩筆規則撤銷，停在線後 0.75 m。

這些判斷都沿用已選中的局部路口、精確里程及固定減速能力。驗證只涵蓋一輛恆速來車、固定路口與特定遮蔽條件。實際路面、辨識漏失、多車互動與人員接管反應都未納入。沒有一個方案同時消除誤停、過晚與撤銷後越線。

## 欄位與重現

`offset` 空白表示未放入對向車。`choice_s` 為選中路口時刻，`release_s` 僅列停後放行，`withdraw_s` 記撤銷，`cause` 表示兩筆、首筆、視距或燈號。`gap_m` 為目標或視距撤銷當下，事後對真實線計算的停止餘量。`margin_m` 為線前停妥時的餘量，`past_m` 為越線後延續原要求至停住的線後距離。`check_s` 記首次視距關卡時刻，`now_m`、`next_m` 分別為當下與多送一筆行進要求後的估計停止餘量。`short_m` 正數代表視距不足。`blink_s` 是假車擷取時刻。

從[桌面環境](RESEARCH.md#重新執行)的儲存庫根目錄執行。[測試](../../openpilot/tools/corolla_sil/test_turn_commit.py)核對前輪 80 筆、佇列模擬、收件時刻、假陽性和保留的失敗。

```bash
(
  set -e
  source .venv/bin/activate
  unset LOG_ROOT PARAMS_ROOT OPENPILOT_PREFIX
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
  out=$(mktemp -d)
  cpu=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
  taskset -c "$cpu" python -m openpilot.tools.corolla_sil.turn_commit --csv "$out/turn_commit.csv"
  taskset -c "$cpu" python -m openpilot.tools.corolla_sil.turn_commit --timed --csv "$out/turn_commit_timed.csv"
  for f in turn_commit.csv turn_commit_timed.csv; do
    cmp "docs/altis/research/$f" "$out/$f"
  done
  taskset -c "$cpu" python -m unittest openpilot.tools.corolla_sil.{test_turn_commit,test_turn_visibility,test_turn_clearance,test_turn_yellow,test_turn_signal,test_turn_sequence,test_turn_landmark,test_turn_reroute,test_turn_fault,test_junction_nav,test_navigation,test_nav_missed}
  taskset -c "$cpu" ruff check openpilot/tools/corolla_sil/{,test_}turn_commit.py
  taskset -c "$cpu" ty check openpilot/tools/corolla_sil/{,test_}turn_commit.py
)
```
