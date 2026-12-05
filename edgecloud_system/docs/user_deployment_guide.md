# EdgeCloud 人臉登入系統：部署與使用指南

本系統分成兩個部分：

1. Android 手機：相機預覽、影像品質評估、Local 人臉模型、Local SQLite
   template、策略選擇，以及把登入／註冊工作送到 Edge 或 Cloud。
2. Edge／Cloud Server：兩個相同的 Docker FastAPI 服務，依不同 profile
   載入 `buffalo_s`／`buffalo_l`、保存各自的 face template，並回傳推論與網路
   時間。

Local 不需要 Docker；Edge 和 Cloud 才需要 Docker。

## 一、使用者需要準備什麼

### Android 手機

- Android 8.0（API 26）以上。
- 可用相機與相機權限。
- 安裝本專案建出的 APK；Android Studio 可開啟 `android/` 後執行 `app`。
- 手機必須能連到 Edge／Cloud 主機的 TCP 8001、8002。

手機本機會保存 Local embedding，不會把原始相片保存到資料庫。登入／註冊時
影像會以 HTTPS 以外的目前研究版 HTTP 傳到設定的節點；正式環境應再加 TLS、
節點驗證與加密儲存。

### Edge／Cloud 主機

- Windows、Linux 或 macOS，安裝 Docker Desktop／Docker Engine 與 Compose。
- 至少開放 TCP 8001（Edge）與 8002（Cloud）。
- 若兩個角色放在同一台電腦，仍啟動兩個 container；若分開放在兩台電腦，
  兩台都使用同一份 `node_server/`，但只啟動自己需要的 service。

## 二、啟動 Edge／Cloud

在 repository 根目錄執行：

```powershell
docker compose -f node_server/docker-compose.yml up --build -d
docker compose -f node_server/docker-compose.yml ps
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8002/health
```

兩個服務的角色由 profile 決定，不是由實體電腦名稱決定：

| 角色 | 預設 host port | profile | 資料目錄 |
|---|---:|---|---|
| Edge | 8001 | `node_server/profiles/edge.json` | `node_server/data/edge` |
| Cloud | 8002 | `node_server/profiles/cloud.json` | `node_server/data/cloud` |

`/health` 與 `/state` 的 `cpu_usage_percent` 是節點主機的即時 CPU 讀值；Docker
內以 `psutil` 取得。`configured_cpu_percent` 才是情境控制中的模擬 CPU 值，兩者
不要混寫成同一個實驗參數。畫面永遠顯示 `cpu_usage_percent`；只有儲存成
`cpu_mode=manual` 時，Rule／State／DQN／DDQN 的決策輸入才會改用
`configured_cpu_percent`。若主機監測套件暫時不可用，`cpu_usage_source` 會標記為
`unavailable`，不會拿情境值冒充實際 CPU。

停止服務：

```powershell
docker compose -f node_server/docker-compose.yml down
```

這個指令不會刪除 `node_server/data/edge` 或 `node_server/data/cloud` 的 template。

## 三、Android 連線設定

### BlueStacks／Android Emulator 與 Server 在同一台電腦

預設值可以直接使用：

```text
Edge URL:  http://10.0.2.2:8001
Cloud URL: http://10.0.2.2:8002
```

`10.0.2.2` 是 Android Emulator 對應到 Windows 主機的 gateway。

### 實體手機與 Server 在同一個區域網路

先在 Server 主機查 IPv4，例如 Windows：

```powershell
Get-NetIPAddress -AddressFamily IPv4 |
  Where-Object { $_.IPAddress -notmatch '^(127\\.|169\\.254\\.)' }
```

假設主機是 `192.168.0.119`，在 App 的右上情境抽屜填入：

```text
Edge URL:  http://192.168.0.119:8001
Cloud URL: http://192.168.0.119:8002
```

按 `SAVE` 後，左上 `EDGE`／`CLOUD` 應出現 CPU、BW、RTT、LOSS 的即時資料。
若顯示 `OFFLINE`，依序檢查：Server 是否健康、Windows Firewall 是否允許
8001／8002、手機與 Server 是否在同一網段、URL 是否使用正確 IP。

## 四、App 使用流程

1. 授予相機權限，等待綠色四角框鎖定臉部。
2. `IMAGE CONFIDENCE` 必須嚴格大於 70；否則按鈕會顯示 `LOW_CONFIDENCE`。
3. 註冊按鈕會連續取得五張正面影像，只顯示 `CAPTURE 1/5` 到 `CAPTURE 5/5`。
4. 五張影像完成後輸入唯一 User ID；空白或取消會中止註冊。
5. 註冊會同步寫入 Local、Edge、Cloud。任一端失敗，畫面會顯示失敗原因。
6. 登入時選擇策略。Local-only、Edge-only、Cloud-only 會固定使用指定節點；
   Rule-based、State-based、Smart EdgeOffload、DQN、DDQN 會依策略選擇並在可重試
   的節點錯誤時 fallback。
7. 登入處理期間畫面鎖定並顯示 `LOGGING IN...`；超過 120 秒顯示
   `LOGIN FAILED: TIMEOUT`。
8. 右下會顯示選定節點與決策、傳到節點、節點運算、傳回的時間細項。
9. Database 可查看 Local／Edge／Cloud 的 template 數；刪除前會確認，確認後
   三端同步刪除同一個 User ID。

## 五、分開部署到不同電腦

- Edge 電腦：保留 `edge` service、`edge.json` 與 Edge data，對外開 8001。
- Cloud 電腦：保留 `cloud` service、`cloud.json` 與 Cloud data，對外開 8002。
- Android 情境抽屜分別填兩台電腦的 LAN IP。
- 若兩台電腦的角色與資料都要互相同步，不能只靠 Docker Compose；目前同步由
  Android 註冊流程同時呼叫兩個 URL 完成，既有資料不會自動回填另一端。

## 六、目前限制

- 研究版使用 HTTP，不適合直接暴露到公網。
- 影像品質分數是進入登入／註冊前的 gate，不是 liveness 保證。
- Edge／Cloud 的 CPU 是實際主機讀值，但網路 BW、RTT、LOSS 仍可在情境抽屜
  中用模型參數控制；它們不是自動量測出的實體網卡測量值。
