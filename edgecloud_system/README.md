\xef\xbb\xbf# EdgeCloud Face Login

本文件說明日常操作方式；第一次安裝、環境設定與建置步驟請看 [setup.md](setup.md)。

## 啟動 Edge 與 Cloud

先啟動 Docker Desktop，再於 PowerShell 進入 `edgecloud_system` 資料夾：

```powershell
docker compose -f node_server/docker-compose.yml up -d --build
docker compose -f node_server/docker-compose.yml ps
```

確認兩個節點都在執行：

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8002/health
```

Edge 使用主機連接埠 `8001`，Cloud 使用 `8002`。第一次啟動會建置 Docker image；節點第一次載入模型也可能需要較長時間。

停止節點服務：

```powershell
docker compose -f node_server/docker-compose.yml down
```

不要加 `-v`，以免移除 Docker volumes。使用者模板資料儲存在 `node_server/data/edge` 和 `node_server/data/cloud`。

## 啟動 Android App

在 Android Studio 開啟 `edgecloud_system/android`，選擇 `app` 執行設定和已啟動的模擬器或實體手機，再按 **Run**。第一次開啟時允許相機權限。App 使用橫向版面；模擬器需提供前鏡頭。

## 設定節點連線

Android Studio 模擬器和 Docker 在同一台 Windows 電腦時，使用：

| 節點 | URL |
|---|---|
| Edge | `http://10.0.2.2:8001` |
| Cloud | `http://10.0.2.2:8002` |

在 App 右上角打開情境面板，填入 **EDGE URL**、**CLOUD URL**，再按 **SAVE**。實體手機請改填執行 Docker 電腦的區域網路 IPv4 位址，例如 `http://192.168.1.20:8001` 和 `http://192.168.1.20:8002`；手機和電腦須在可互通的網路，Windows 防火牆也須允許 TCP 8001、8002。

## 註冊與登入

1. 將臉放在鏡頭中央，確認 **IMAGE CONFIDENCE** 高於 70。
2. 按 **REGISTER**，依畫面提示完成 5 張臉部影像擷取。
3. 在使用者 ID 視窗輸入 ID 並送出；等候 **REGISTER SUCCESS**。
4. 註冊成功後，按 **LOGIN** 進行人臉驗證。

註冊會將模板寫入 Local、Edge 和 Cloud；開始前請確認兩個遠端節點都在線。第一次推論可能因模型載入而較慢。登入成功後，結果面板的 **NODE** 會顯示實際處理該次登入的節點。

## 策略與情境面板

- **DDQN／DQN** 依節點狀態選擇 Local、Edge 或 Cloud；每次選擇可能不同。
- **Local-only、Edge-only、Cloud-only** 固定使用指定節點。
- **Rule-based、State-based、Smart EdgeOffload** 使用各自的節點選擇規則。
- 情境面板可切換 CPU、頻寬、RTT、封包遺失率的自動或手動值；變更後按 **SAVE**。

畫面上的 CPU 是節點回報的實際使用率；手動設定的 CPU 是策略測試輸入，兩者分開顯示。

## 常見狀況

| 畫面或錯誤 | 處理方式 |
|---|---|
| `EDGE OFFLINE` 或 `CLOUD OFFLINE` | 檢查 Docker Compose 狀態及 `8001/health`、`8002/health`，並確認 App URL 正確。 |
| `NO_TEMPLATE` | 先完成註冊，確認出現 `REGISTER SUCCESS`，再登入。 |
| `LOW_CONFIDENCE` | 正面看鏡頭、調整光線和距離，等信心值高於 70。 |
| `No available camera can be found` | AVD 的 Front Camera 設成 `Webcam0` 或 `Emulated`，儲存後冷啟動；要看到真實臉部請使用 Webcam0 或實體手機。 |
| 登入／註冊花很久 | 首次節點模型載入可能較慢；查看 Docker logs 確認模型下載及服務狀態。 |

查看節點日誌：

```powershell
docker compose -f node_server/docker-compose.yml logs -f edge cloud
```

## 專案內容

- `android/`：Android 人臉登入 App 與本機推論模型。
- `node_server/`：Edge／Cloud FastAPI 服務、Compose 設定、節點 profile 與資料目錄。
- `src/`、`experiments_v2/`、`configs/`、`tools/`、`tests/`：SimPy、DQN／DDQN 和研究實驗程式。
- `docs/DELIVERY_GUIDE.md`：部署架構、研究流程與較完整的交付說明。
