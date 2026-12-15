# AI Rubik's Cube WR Challenge (2.51s @ 15 TPS) — 3D Live Solver

以**自監督深度神經網路（DNN）**挑戰 3×3 魔術方塊世界紀錄 **2.51 秒**的即時 3D 視覺化專案：輸入或隨機產生 WCA 打亂公式，由本地預訓練 DNN＋Beam Search 算出解法，並鎖定在可調的 **TPS（預設 15.0 步/秒）** 下同步播放 3D 復原動畫與即時碼錶判定。

![Demo Preview](preview.png)

## 3D solver comparison

How much of a solve is search time, and how much is playback? I connected a pretrained [AlphaCube](https://github.com/kyo-takano/alphacube) model and a Kociemba baseline to the same FastAPI backend, then built a 3D replay with adjustable speed and per-step predictions. The model weights come from the upstream project.

**[Preview the interface](preview.png)** · Run the local server below to try both solvers. The frontend needs the Python backend and access to the cubing.js CDN.

For a repeatable check, enter `R U F2 L D B2 R2 U2`. Apply each solution to a fresh cube with that scramble and verify that both reach the solved state. Compare search time separately from simulated playback time (move count divided by turns per second). The 2.51 s line is a visual reference only. No physical speedcubing record is claimed.

## 為什麼做這個專案？

- **真正用 AI 解題，而非規則查表**：後端採用 [AlphaCube](https://github.com/kyo-takano/alphacube)（基於 [EfficientCube](https://github.com/kyo-takano/efficientcube) 論文的自監督學習 DNN），AI 路徑使用神經網路搜尋，另以 Kociemba 兩階段演算法作為比較基準。
- **寫實的 15 TPS 世界紀錄挑戰**：一般 3D 播放器若不限速會瞬間轉完、難以觀察。本專案直接對齊 `<twisty-player>` 內部動畫時間軸，讓使用者在 **5–20 TPS（預設 15.0 TPS）** 的速度限制下，即時觀察 AI 能否打破 **2.51 秒**世界紀錄。

## 核心技術與實測數據

- **AI 模型**：`alphacube` 預訓練 `large` 模型（`Model_v1`，約 **1.19 億參數**，324 維貼紙 one-hot 輸入 → 8 層 4096 寬度 `Linear + BatchNorm` → 18 種 HTM 轉法機率輸出），搭配 **Beam Search**。
- **3D 渲染**：[cubing.js](https://github.com/cubing/cubing.js)（Three.js 底層 `<twisty-player>` Web Component），支援滑鼠自由拖曳旋轉、精準時間軸同步與單步回放。
- **實測結果（Apple Silicon MPS GPU, Beam Width = 256, 20 局隨機 20 步打亂 Benchmark）**：
  - **模擬時間低於 2.51s 的比例（15.0 TPS 執行）**：**100%**（含 AI 思考時間亦為 **100%**）
  - **平均步數（HTM）**：AlphaCube DNN **20.05 步** vs. 傳統 Kociemba **20.30 步**（步數範圍 18–22 步）
  - **≤20 步（上帝之數內）比例**：**60%**（12 / 20 局）
  - **平均耗時**：AI 思考 **0.156 秒**（Kociemba ~16 ms）＋ 15 TPS 3D 執行 **1.34 秒**

## 主要功能

- **WR 2.51s 基準線進度條＋三方同局對決**：同一打亂同步對比 `AlphaCube DNN`、`Kociemba 兩階段` 與 `人類 WR 2.51s`。
- **即時步驟同步高亮＋DNN Top-3 信心度**：3D 播放時同步高亮每一步並顯示神經網路真實 Top-3 候選動作機率，點擊任意步驟可跳轉檢視。
- **一鍵多局 Benchmark 分布圖**：支援連續實測 10 / 20 / 50 局，自動繪製步數分布長條圖（標註上帝之數 ≤20 步區間）與破紀錄勝率。
- **耿暄一 2.51s 嵌入式影片＋DNN 架構圖解**：整合世界紀錄對照影片與 1.19 億參數網路結構說明。

## 快速開始

> 首次啟動時 `alphacube` 會自動下載預訓練權重並快取於本機（約 1 分鐘），之後重啟約 2 秒即可就緒。

```bash
git clone https://github.com/yuheng-66/ai-rubiks-wr-3d.git
cd ai-rubiks-wr-3d

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn server:app --host 127.0.0.1 --port 8789
```

接著在瀏覽器開啟 `http://127.0.0.1:8789`：
1. 點擊 **「🎲 新隨機打亂」**（或貼上任意 WCA 標準打亂公式）。
2. 調整 **TPS 滑桿**（預設 `15.0 TPS`）與 **Beam Search 寬度**（128–1024）。
3. 點擊 **「🧠 AI 求解並挑戰 2.51s」**，觀察即時碼錶與 3D 魔方復原動畫。

## 專案結構

```text
.
├── server.py         # FastAPI 後端：隨機打亂產生器 + AlphaCube DNN 求解 API
├── index.html        # 單檔前端：cubing.js 3D 魔方、精準 TPS 控制器與 WR 2.51s 碼錶
├── requirements.txt  # Python 依賴
├── preview.png       # 模擬播放畫面截圖
└── LICENSE           # MIT License
```

## 參考世界紀錄

- **耿暄一（Xuanyi Geng）2.51 秒 3×3 世界紀錄**（Guangzhou Grand Open 2026）：[YouTube 影片](https://www.youtube.com/watch?v=t_DZoK3KXnk)

## UI 設計規範

- 介面依照 [VoltAgent/awesome-design-md](https://github.com/VoltAgent/awesome-design-md) 的 `linear.app` 設計系統（收錄於本專案 [DESIGN.md](DESIGN.md)）打造：極深黑畫布（`#010102`）、炭灰卡片（`#0f1011`）、1px hairline 邊框（`#23252a`）與單一靛紫重點色（`#5e6ad2`）。

## 致謝與授權

- AI 求解核心：[kyo-takano/alphacube](https://github.com/kyo-takano/alphacube)（MIT）
- 3D 魔方渲染：[cubing/cubing.js](https://github.com/cubing/cubing.js)（透過 CDN 載入）
- 本專案程式碼採用 [MIT License](LICENSE)。
