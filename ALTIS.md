# Toyota Corolla Altis 1.8 汽油版（TSS 2.0）專用 sunnypilot 分支

對象：comma 3X ＋ 2019 年 11 月出廠的 Corolla Altis 1.8 汽油版（車型指紋 `TOYOTA_COROLLA_TSS2`）。

基底是 sunnypilot `master`（commit `8d29098`，2026-12-30），在上面加了一項針對這台車的功能、一套模擬驗證工具和這份說明。

## 先講清楚的三件事

1. **這不會超越 Tesla FSD，也不可能。** openpilot / sunnypilot 是 Level 2 駕駛輔助：一顆前鏡頭加原廠雷達，駕駛必須全程監督。它不會自己變換車道避障、不會處理路口號誌的所有情況，行駛模型也不是在這裡訓練的。這個分支能做的是把 sunnypilot 在「這一台車」上調得更合適。
2. **以下所有數字都來自模擬，沒有一項在實車上驗證過。** 模擬用的是真實 Corolla 的行車紀錄，但它仍然是模擬。
3. **安全機制完全沒動。** panda 的力矩與加減速上限、駕駛監控、轉向力矩上限都和上游一樣。新增的功能只會讓車「在彎道前慢一點」。

## 改了什麼

### 1. 轉向極限彎道限速（Steering Limit Curve Speed）

這台車的電動輔助轉向（EPS）在 openpilot 可用的力矩上限下，能維持的橫向加速度量測結果是：

| 車速 | EPS 力矩用盡時的橫向加速度（中位數） |
|---|---|
| 18–43 km/h | 1.82 m/s² |
| 43–72 km/h | 1.87 m/s² |
| 72–97 km/h | 3.1 m/s² |

超過這個值，方向盤就轉不進去，車會往彎外偏，螢幕跳出「請接手」。真實紀錄裡，Corolla 在 openpilot 啟用時每小時有 5–7 次把轉向力矩用到極限，每次約半秒，車速中位數 35 km/h。

新功能讀取行駛模型預測的路徑曲率，算出每一段彎道 EPS 撐得住的最高車速（留 10% 餘裕），然後限制加速度，讓車在進彎前就降到那個速度。直線和緩彎完全不受影響。

- 最大煞車 2 m/s²，煞車建立速度 1.5 m/s³，不會把車速壓到 11 km/h 以下
- 只在「sunnypilot 控制縱向」時作用
- 車機設定 → Cruise → **Steering Limit Curve Speed** 可關閉，預設開啟
- 程式：`openpilot/sunnypilot/selfdrive/controls/lib/steer_limit_speed.py`

### 2. 模擬驗證工具 `openpilot/tools/corolla_sim`

用公開資料集 commaCarSegments 中 53 台 1.8 汽油 Corolla 和 7 台台灣製 Corolla 的行車紀錄，辨識出這台車的油門／煞車反應，再讓真正的規劃器、縱向控制器和 Toyota CarController 在上面閉迴路跑。內容與限制見 [`openpilot/tools/corolla_sim/README.md`](openpilot/tools/corolla_sim/README.md)。

## 模擬結果

### 彎道（170 條路：8 條合成、162 條真實紀錄）

「上游」這一列是最壞情況：假設行駛模型完全不會自己為彎道減速。實車上模型會減速，所以實際差距比表中小，會集中在模型認為舒適、但 EPS 撐不住的彎。

| 版本 | 路面需求超過 EPS 極限的時間（秒／100 km） | 超限的彎道數 | 最大超出量（m/s²） | 最大減速度 p95（m/s²） | 行駛時間／原紀錄 |
|---|---|---|---|---|---|
| 上游 sunnypilot | 177.7 | 73 | 40.1 | 0.52 | 0.91 |
| 上游＋Smart Cruise Control - Vision | 127.0 | 53 | 22.1 | 0.56 | 0.95 |
| 本分支 | 11.9 | 16 | 0.90 | 1.10 | 0.97 |
| 本分支＋Smart Cruise Control - Vision | 9.4 | 11 | 0.90 | 1.10 | 0.98 |

剩下的 16 條主要是「紀錄一開始就已經在彎裡而且超速」的情況。沒有任何一條路比上游差。

幾條合成彎道（設定速度 → 彎中橫向加速度）：

| 彎道 | 上游 | 本分支 | 本分支最大減速度／jerk |
|---|---|---|---|
| 高速公路 R600，100 km/h | 1.29 | 1.29（不減速） | 0／0 |
| 匝道 R150，90 km/h | 3.84 | 1.74 | 0.77 m/s²／1.3 m/s³ |
| 環道 R60，80 km/h | 7.51 | 1.76 | 0.85／1.3 |
| 山路 R40，60 km/h | 6.14 | 1.75 | 0.63／1.4 |
| 髮夾彎 R18，50 km/h | 9.24 | 1.77 | 0.59／1.7 |

### 跟車（405 段真實前車重播共 5.0 小時，加 19 個合成情境）

新功能在直線上不作用，424 個情境的結果和上游逐項相同。上游本身的表現：

| | 1.8 汽油車紀錄（316 段） | 台灣車紀錄（89 段） |
|---|---|---|
| 碰撞 | 0 | 0 |
| 距碰撞不到 2 秒的時間 | 0 秒 | 0 秒 |
| 最低碰撞時間（第 5 百分位） | 4.3 秒 | 3.9 秒 |
| 跟車時距中位數 | 1.85 秒 | 1.89 秒 |
| 前車起步後到本車移動 | 2.7 秒 | 3.8 秒 |
| 停車時與前車距離 | 6.6 m | 6.7 m |

合成情境 19 個中有 2 個碰撞，上游和本分支都一樣：

- 前車 60 km/h 以 5 m/s² 急煞到停：以約 5 km/h 碰上
- 前車 110 km/h 以 6 m/s² 急煞到停：超出 ACC 最大煞車力（3.5 m/s²）的物理極限

這兩種情況靠的是原廠 PCS 自動緊急煞車和駕駛本人，openpilot 的 ACC 不是設計來處理的。跟車模式選 Aggressive 時第一個情境更糟（多衝 1.3 m）。

## 試過但沒有放進來的

| 想法 | 結果 | 決定 |
|---|---|---|
| 前車急煞時跳過規劃器的平滑、直接全力煞車 | 套在 6.5 小時真實跟車資料上，每小時觸發 3.7 次，24 次裡 7 次是誤觸發（前車減速轉彎離開、雷達誤目標） | 不採用：幻影煞車比它解決的問題更危險 |
| 急煞末段不讓煞車提早放鬆 | 只多出 0.14 m，改變不了結果 | 移除 |
| Toyota TSS2 smooth 調校 | 頓挫時間 11.2 → 11.1 秒／小時，沒有可量測的差別 | 開不開都可以 |
| 縮短起步延遲 | 2.7 秒裡約 0.5 秒是 Toyota CarController 把煞車指令從 −2 m/s² 解除的速率限制，程式在 opendbc 子模組裡 | 未修改，留作後續 |
| 補償低速油門暴衝（35 km/h 以下實際加速度約為指令的 1.5 倍） | 只能用同一個車輛模型驗證自己，等於自己考自己 | 不採用，需要實車資料 |

## 安裝到 comma 3X

這個分支是原始碼，不是預先編譯的版本，第一次開機會在車機上編譯，需要一段時間。以下步驟和官方安裝程式做的事相同，但**我沒有實機可以測試**。

1. 車機 設定 → Developer → 開啟 Enable SSH，在 SSH Keys 填入你的 GitHub 帳號（會使用該帳號的 SSH 公鑰）。
2. 電腦和車機連同一個 Wi-Fi，`ssh comma@<車機 IP>`。
3. 在車機上執行：

```bash
cd /data
mv openpilot openpilot.bak        # 保留原本的安裝
git -c submodule.tinygrad.update=none clone --depth=1 --recurse-submodules \
  -b claude/dreamy-gauss-wj3uh1 https://github.com/Miiduoa/autopilot.git openpilot
cd openpilot && ./tools/lfs.sh pull   # 模型、字型、圖示（從 sunnypilot 的公開儲存區下載）
sudo reboot
```

還原：`cd /data && rm -rf openpilot && mv openpilot.bak openpilot && sudo reboot`。

官方的安裝網址（`installer.comma.ai/帳號/分支`）只認名為 `openpilot` 的 repo，這個 repo 叫 `autopilot`，所以要用上面的 SSH 方式。

## 建議設定

| 設定 | 建議 | 依據 |
|---|---|---|
| Steering Limit Curve Speed | 開（預設） | 上表 |
| Smart Cruise Control - Vision | 開 | 兩者併用在模擬中最好（9.4 秒／100 km） |
| 駕駛風格（Driving Personality） | Standard | Aggressive 跟車較近，急煞情境較差。這個版本的 Relaxed 與 Standard 跟車時距相同（1.45 秒） |
| Vehicle → Enforce Factory Longitudinal Control | 關 | 開了之後縱向交還原廠 ACC，彎道限速不作用 |

其他 sunnypilot 功能（MADS、NNLC、自動變換車道等）我沒有模擬過，不做建議。

## 第一次上路

- 確認車機認出的車型是 Corolla TSS2。
- 先在熟悉、車少的彎道試。預期行為是進彎前平順收油或輕煞，彎中維持，出彎回到設定速度。
- 如果在直線或緩彎出現不明減速，到設定頁把 Steering Limit Curve Speed 關掉，行為就回到上游。
- 手放在方向盤上，隨時準備接手。踩油門可以蓋過減速。

## 限制

- 車輛模型和 EPS 極限來自 53 台美規 1.8 汽油 Corolla 的中位數，不是你這一台。7 台台灣製 Corolla（多為油電）轉向用盡時的橫向加速度中位數是 2.04 m/s²（只有 9 次事件），美規車是 1.84 m/s²，限速採用較保守的美規值。
- 彎道功能依賴行駛模型看得到彎。模型沒看到的彎（夜間、大雨、視線被擋）它幫不上忙。
- 模擬沒有鏡頭和行駛模型，車道維持本身沒有被驗證。
- 台灣 2019 年式 1.8 汽油版各車型等級的 ACC 是否全速域、有無電子駐車，我沒有查證。如果原廠 ACC 不支援停走，openpilot 的停走行為也會受限。

## 重跑模擬

```bash
uv sync --frozen --all-extras && source .venv/bin/activate
scons -j4 --minimal openpilot/common openpilot/cereal msgq_repo openpilot/selfdrive/controls/lib/longitudinal_mpc_lib
python openpilot/tools/corolla_sim/run.py                      # 本分支
python openpilot/tools/corolla_sim/run.py --variant baseline   # 上游，對照用
python tools/test_runner.py openpilot/tools/corolla_sim/tests openpilot/sunnypilot/selfdrive/controls/lib/tests/test_steer_limit_speed.py
```

## 跟上游同步

```bash
git remote add upstream https://github.com/sunnypilot/sunnypilot.git
git fetch upstream master && git merge upstream/master
```

本分支對上游既有檔案只改了七個檔，都是幾行（規劃器兩個檔、參數表、設定頁、設定頁定義兩個檔、README），合併衝突應該很少。合併後請重跑上面的模擬和測試。
