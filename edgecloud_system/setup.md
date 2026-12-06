# EdgeCloud Face Login 設定步驟

本文件用於首次安裝、設定與啟動。日常註冊、登入、切換策略及停止服務請看 [README.md](README.md)。

## 1. 安裝需求

### Android App

- Android Studio 版本須支援專案使用的 Android Gradle Plugin `8.5.2`（Android Studio Koala 或相容更新版）。如果 IDE 提示最高只支援 AGP 8.4，請先更新 Android Studio。
- Android SDK Platform 35、Platform Tools、Build Tools 35.x。
- JDK 17；Android Studio 的 JBR 17 可用。
- 本專案沒有 Gradle Wrapper。安裝 Gradle 8.7，並在 Android Studio 選擇：
  `Settings → Build, Execution, Deployment → Build Tools → Gradle`。
  將 **Distribution** 設為 **Local installation**，**Gradle home** 指向解壓後的 `gradle-8.7` 資料夾，**Gradle JDK** 設為 JDK 17。

### Edge／Cloud 節點

- Docker Desktop（Windows/macOS）或 Docker Engine 與 Docker Compose（Linux）。使用 Docker Desktop 時請使用 Linux containers。
- 第一次建置 image 及下載 InsightFace 模型需要網路連線。
- 同一台電腦執行兩個節點時，需可使用 TCP 8001 和 8002。

### Android 裝置或模擬器

- Android 8.0（API 26）以上的實體手機，或 Android Studio AVD。
- AVD 建議使用 API 35。到 **Device Manager → Edit → Additional settings → Camera**，將 **Front** 設為 `Webcam0`（電腦網路攝影機）或 `Emulated`（虛擬相機）。使用 Webcam0 時，Windows **設定 → 隱私權與安全性 → 相機**須允許桌面應用程式存取相機。

## 2. 設定 Edge／Cloud profile

Compose 會掛載以下設定檔；專案已附上預設設定：

- `node_server/profiles/edge.json`：Edge 使用 `buffalo_s`。
- `node_server/profiles/cloud.json`：Cloud 使用 `buffalo_l`。

節點模板資料分別儲存在 `node_server/data/edge` 和 `node_server/data/cloud`。請勿把包含人臉模板的資料目錄提交至公開版本控制。

## 3. 啟動 Docker 節點

開啟 PowerShell，進入 `edgecloud_system` 資料夾（也就是本文件所在目錄），執行：

```powershell
docker compose -f node_server/docker-compose.yml up -d --build
docker compose -f node_server/docker-compose.yml ps
```

確認 Edge 和 Cloud health endpoint 有回應：

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8002/health
```

若服務未啟動，查看日誌：

```powershell
docker compose -f node_server/docker-compose.yml logs --tail 100 edge cloud
```

## 4. 設定 Android Studio 並啟動 App

1. 在 Android Studio 開啟 `edgecloud_system/android` 資料夾。
2. 等待 Gradle Sync 完成；如尚未設定 Gradle，依第 1 節設定 Gradle 8.7 和 JDK 17。
3. 建立或選擇 **Android App** 執行設定，Module 選 `app`。
4. 在 Device Manager 建立並啟動 AVD，或連接已開啟 USB 偵錯的 Android 手機。
5. 選擇該裝置，按 **Run**；首次開啟 App 時允許相機權限。

App 固定使用橫向畫面。若 AVD 顯示 `No available camera can be found`，檢查 AVD 的 Front Camera 設定，儲存後執行 **Cold Boot Now**。使用 `Emulated` 可確認 App 預覽流程；要辨識真實人臉，請使用 Webcam0 或實體手機。

## 5. 設定 App 連線網址

### Android Studio Emulator

若 Docker 和 Emulator 在同一台電腦，使用 Emulator 的主機閘道位址：

```text
EDGE URL  http://10.0.2.2:8001
CLOUD URL http://10.0.2.2:8002
```

`10.0.2.2` 是 Android Studio Emulator 連回開發主機的特殊位址；App 內的 `localhost` 只會指向模擬器本身。

### 實體手機

在 Windows 執行 `ipconfig`，找出連接同一個 Wi-Fi 的電腦 IPv4。將 `<PC_IP>` 換成該位址，例如：

```text
EDGE URL  http://<PC_IP>:8001
CLOUD URL http://<PC_IP>:8002
```

手機和 Docker 主機必須能互相連線；如 Windows 防火牆阻擋連線，允許 TCP 8001 和 8002。若 Edge 和 Cloud 位於不同電腦，兩個 URL 分別填入各自主機的 IP。

在 App 右上角打開 Scenario 面板，填好 URL，按 **SAVE**。待左側 Edge／Cloud 狀態不再顯示 `OFFLINE`，再進行註冊。

## 6. 首次使用

1. 對著鏡頭，確認信心值高於 70。
2. 按 **REGISTER**，依提示完成 5 張影像擷取並輸入使用者 ID。
3. 等待 **REGISTER SUCCESS**，再按 **LOGIN**。

首次節點推論會載入模型，可能需要較長時間。`LOGIN FAILED: NO_TEMPLATE` 表示該節點沒有該使用者的註冊資料；先確認註冊成功且 Edge、Cloud 都在線。

## 7. 停止服務

在 `edgecloud_system` 目錄執行：

```powershell
docker compose -f node_server/docker-compose.yml down
```

此指令停止並移除容器，不會刪除節點的 bind-mounted 資料。不要使用 `down -v`，除非你明確要移除 Docker volumes。
