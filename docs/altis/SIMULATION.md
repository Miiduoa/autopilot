# Corolla 閉迴路模擬：做法與假設

程式在 `openpilot/tools/corolla_sil/`。

| 檔案 | 內容 |
|---|---|
| `plant.py` | 車輛縱向物理：PCM 收到加速度指令後，車子實際怎麼動 |
| `simulated_car.py` | CAN 層級的虛擬 Corolla：送出與實車相同的訊息，並像 PCM 一樣讀取 openpilot 的 `ACC_CONTROL` |
| `sim.py` | 把真正的 radard、規劃器、LongControl、Toyota CarController、panda 安全層接成閉迴路 |
| `scenarios.py` | 情境庫 |
| `test_corolla_sil.py` | 把情境庫跑成測試 |
| `envelope.py` | 極限掃描 |

## 什麼是真的，什麼是模型

**真的（就是上車跑的那份程式）**：`RadarD`（含視覺與雷達配對）、`LongitudinalPlanner`（含 acados MPC、Smart Cruise Control、速限模組、轉向極限彎道限速）、
`LongControl`、Toyota `CarInterface` / `CarState` / `CarController`（含停車輕保持）、panda 安全層的 C 程式（透過 libsafety）。

設定照裝置的預設值：停車輕保持與彎道限速都開著。`ClosedLoop(..., light_standstill_hold=False)` 與把 `SteerLimitSpeed` 設為關，可以各自關掉來對照。
道路可以有曲率（`Scenario.curvature`），模型的預測路徑會照著彎；模型本身不會為彎道減速，這是對彎道限速最不利的假設。

**模型**：

1. 車輛物理（`plant.py`）
2. PCM 的定速狀態機（`simulated_car.py`）
3. 感知輸入：雷達點，以及駕駛模型的前車輸出與駕駛動作

## 車輛物理怎麼來的

資料：Hugging Face 上的 `commaai/commaCarSegments`，其中 `TOYOTA_COROLLA_TSS2` 有 8559 段、253 台車。隨機抽 400 段，另外針對 `ACC_TYPE` = 2 的車再取 204 段。

步驟：

1. 用真正的 Toyota `CarInterface` 重播每一段 CAN，取得車速、加速度、定速狀態。
2. 從匯流排上 openpilot 自己送出的 `ACC_CONTROL`（`src` = 128 的回音）取得當時的加速度指令。
3. 在速度域擬合「延遲 + 一階落後」：把指令通過候選模型積分成速度，與實測車速比較。每個視窗各自扣除偏差，避免坡度影響。
4. 煞車與加速分開擬合。

汽油版 333 個視窗的結果：煞車總落後約 0.15–0.20 秒，加速約 0.30–0.40 秒。
油電版 240 個視窗得到 0.05–0.10 秒，與上游程式對兩者的設定（汽油 0.15、油電 0.05）一致。

停車行為讀自紀錄：10 次接合中停車，PCM 都維持在狀態 8（作動中），`RELEASE_STANDSTILL` 一直為 1，再起步從送出正加速度到車輪轉動 0.68–0.91 秒。

`PESSIMISTIC` 是刻意放慢的版本，用來確認結論不依賴擬合的精確度。

## 感知的假設

模擬回答的是「**給定這樣的感知，車子來不來得及**」，不是「模型看不看得到」。每個目標物可以設定：

- 雷達有沒有回波、雷達多遠開始有、延遲多久
- 模型把它當成前車的機率、多遠開始、延遲多久、速度估計誤差

模型對前車未來動作的預測有兩種模式：

- **預設：不預知**。模型只知道前車 0.2 秒前的速度與加速度，並沿用 radard 追蹤器的規則：煞得越久，就預期它會繼續煞越久。
- `model_foresees=True`：模型完全知道前車接下來會做什麼。上游自己的縱向情境測試預設採用這個假設。

兩者差距很大。前車從 100 km/h 以 0.9 g 急煞：不預知會以約 70 km/h 撞上，完全預知則安全停下。
真實模型落在兩者之間，所以文件裡的極限表採用不預知，屬於保守估計。

駕駛模型自己的駕駛策略（`action.desiredAcceleration`）預設「永遠不主動減速」，等於只靠前車邏輯煞車。
這與上游測試的做法相同，也是保守假設：現實中模型有時會自己為行人或紅燈減速。

## 情境分組

- **CORE**：日常狀況，系統應該處理得好。出現碰撞、過猛的煞車，或任何被 panda 擋下的訊框，都算程式錯誤。
- **LIMIT**：超出能力的狀況，預期結果就是碰撞。寫成測試是為了把極限記錄下來。
- **WHATIF**：行為與實車紀錄不同的假設車。目前只有一個：PCM 在 45 km/h 以下會自己解除（DBC 檔對 `ACC_TYPE` = 2 的描述）。
  結果是前車煞停時 ACC 中途退出、車子滑行撞上，這就是為什麼第一次上路必須確認你的車低速時 ACC 不會自己解除。

## 加一個情境

```python
from openpilot.tools.corolla_sil.sim import Scenario, Target, run
from openpilot.tools.corolla_sil.plant import PESSIMISTIC

sc = Scenario("60 km/h 遇到 40 公尺外才被當成前車的靜止車", 20, v0=60 / 3.6, set_speed_kph=60,
              targets=[Target(x0=150, vision_range=40)])
print(run(sc, plant=PESSIMISTIC).summary())
```

## 已知的不足

- 只有縱向。沒有轉向、沒有車道、沒有側向動態。
- 車輛模型是線性的「延遲 + 落後」，沒有引擎扭力曲線、變速箱、輪胎抓地極限，也沒有濕滑路面。
- 極低速蠕行沒有建模。車子停住之後，在收到夠久的正向請求之前不會動，所以**停車輕保持在實車上停不停得住，這裡回答不了**。
- 彎道只影響規劃器看到的路徑。車子實際上轉不轉得過去沒有模擬，只拿路面需要的橫向加速度和量測到的轉向能力相比。
- 加裝的全速域 ACC 模組沒有建模，因為不知道它做什麼。對它的處理方式是另一個工具 `drive_check.py`：不模擬，而是讀實車的行車紀錄找干擾的跡象，見 [README.md](README.md)。
- 原廠 PCS 自動緊急煞車沒有建模，所以 LIMIT 情境裡的碰撞是「只有 openpilot 在煞車」的結果。
- 雷達是理想的：沒有雜訊、沒有假目標、不會跟丟。
