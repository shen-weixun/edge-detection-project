# EdgeCloud 人臉登入系統：安裝、部署、操作與實驗重現

這份文件是給第一次拿到系統的人使用。它不只說明按鈕怎麼操作，也列出每一端要先安裝什麼、要下載什麼、如何連線，以及如何重現 E1–E5 實驗。

## 1. 系統分工

| 位置 | 負責內容 | 是否需要 Docker |
|---|---|---|
| Android 手機或 BlueStacks | 相機、臉框、影像信心分數、LocalFaceEngine、策略決策、登入／註冊 UI | 否 |
| Edge 電腦 | buffalo_s、Edge queue、Edge template database、FastAPI API | 是 |
| Cloud 電腦 | buffalo_l、Cloud queue、Cloud template database、FastAPI API | 是 |
| 實驗電腦 | SimPy、workload、DQN／DDQN 訓練與 E1–E5 圖表 | 否；可與 Edge／Cloud 共用電腦 |

Edge 與 Cloud 使用同一份 Server 程式，但由不同 profile 決定角色、模型、平行任務數與基準網路參數。Local 不在 Docker 中，而是 Android App 內的 LocalFaceEngine。

## 2. 開始前要安裝或下載什麼

### 2.1 Edge／Cloud 主機：必要安裝

每一台要執行 Edge 或 Cloud 的電腦都需要：

1. Docker Desktop（Windows／macOS）或 Docker Engine + Docker Compose（Linux）。
2. 可連到手機的區域網路。
3. Windows 防火牆允許 TCP 8001 與 8002；若 Edge 和 Cloud 分開，兩台主機各開放自己的服務埠。
4. 第一次建立 Docker image 時需要網路，因為 Python 套件會從 PyPI 安裝。
5. 第一次真正執行人臉註冊／登入時，InsightFace 可能需要下載 buffalo_s 或 buffalo_l 模型權重；第一次啟動請讓容器可以連外網。

下載入口：

- Docker Desktop：<https://www.docker.com/products/docker-desktop/>
- Docker 安裝文件：<https://docs.docker.com/desktop/>

Edge／Cloud 主機不需要安裝 Python、Android Studio 或 Android SDK；Python 會安裝在 Docker image 內。

### 2.2 Android 使用端：直接使用 APK

若只要使用系統，不需要安裝 Android Studio。交付包已包含：

    android/apk/EdgeCloudFaceLogin-debug.apk

可用下列任一方式安裝：

- 將 APK 傳到手機後直接點擊安裝。
- BlueStacks 直接拖曳 APK 到模擬器視窗。
- 使用 ADB：

    adb devices
    adb install -r android/apk/EdgeCloudFaceLogin-debug.apk

Android 端需要：

- Android 8.0／API 26 以上。
- 可用相機。
- 相機權限。
- 能連到 Edge／Cloud 主機的網路。

BlueStacks 使用者另外需要在 BlueStacks 開啟相機，並確認 ADB 狀態不是 offline。若只是要操作 App，不必在手機安裝 Python 或 Docker。

### 2.3 Android 開發端：要自行編譯 APK 時

只有需要修改 Android 程式碼時才需要安裝：

1. Android Studio：<https://developer.android.com/studio>
2. Android SDK Platform 35。
3. Android SDK Build-Tools 35.x。
4. Android SDK Platform-Tools（提供 adb）。
5. JDK 17；Android Studio 內建的 JDK 17 可使用。

開啟交付包的 android 資料夾，讓 Android Studio 完成 Gradle sync，再執行 app。本專案目前沒有 Gradle wrapper，因此第一次編譯應使用 Android Studio 設定的 Gradle distribution。

### 2.4 實驗電腦：必要安裝

重現 SimPy、DQN／DDQN 與 E1–E5 需要：

1. Python 3.11。
2. Git（只有要重新下載外部參考專案時才需要）。
3. 建議使用虛擬環境。

下載入口：

- Python：<https://www.python.org/downloads/>
- Git：<https://git-scm.com/downloads>

PowerShell 安裝：

    cd <交付包根目錄>
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

若 PowerShell 禁止啟用虛擬環境，可只在目前使用者範圍開啟：

    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

### 2.5 實驗資料：哪些要下載，哪些不用

E1、E3、E4、E5 與 DQN／DDQN 訓練使用虛擬 workload 和 SimPy，不需要下載人臉影像。

E2 若要重新做真實人臉影像校準，才需要依資料集授權自行取得：

- LFW
- OODFace LFW-C
- CPLFW（若要重跑 cross-pose 條件）
- 其他研究情境指定的資料集

資料應放在：

    artifacts/face_data/

資料集不可直接從本交付包推定已取得；請依各資料集官方下載頁與授權條件取得。詳細資料夾格式請看 artifacts/face_data/README.txt。

## 3. 啟動 Edge 與 Cloud

### 3.1 同一台電腦同時模擬 Edge／Cloud

在交付包根目錄執行：

    docker compose -f node_server/docker-compose.yml up -d --build
    docker compose -f node_server/docker-compose.yml ps

驗證：

    Invoke-RestMethod http://127.0.0.1:8001/health
    Invoke-RestMethod http://127.0.0.1:8002/health
    Invoke-RestMethod http://127.0.0.1:8001/state
    Invoke-RestMethod http://127.0.0.1:8002/state

預期：

- Edge 對外使用 8001，profile 是 node_server/profiles/edge.json。
- Cloud 對外使用 8002，profile 是 node_server/profiles/cloud.json。
- health 回傳正常，state 能看到模型、CPU 與網路狀態。

停止服務：

    docker compose -f node_server/docker-compose.yml down

不要使用 down -v 作為一般停止方式。Node template 以 bind mount 放在 node_server/data/edge 和 node_server/data/cloud，停止服務不會刪除它們。

### 3.2 Edge 與 Cloud 分開在兩台電腦

兩台電腦都複製同一份交付包，但只啟動自己的 service。

Edge 電腦：

    docker compose -f node_server/docker-compose.yml up -d --build edge
    Invoke-RestMethod http://127.0.0.1:8001/health

Cloud 電腦：

    docker compose -f node_server/docker-compose.yml up -d --build cloud
    Invoke-RestMethod http://127.0.0.1:8002/health

此時手機不可以再填 10.0.2.2，而要填兩台主機的區域網路 IP。例如：

    Edge URL:  http://192.168.1.20:8001
    Cloud URL: http://192.168.1.21:8002

Windows 查詢區域網路 IPv4：

    Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notmatch '^(127\.|169\.254\.)' }

若手機顯示節點離線，先在手機以外的電腦測試該 IP 和 port，再檢查 Windows Firewall、Wi-Fi 是否為同一個區域網路，以及 Docker 是否正在執行。

## 4. Android App 連線與操作

### 4.1 連線位址

BlueStacks／Android Emulator 與 Docker 在同一台 Windows 電腦：

    Edge URL:  http://10.0.2.2:8001
    Cloud URL: http://10.0.2.2:8002

實體手機與 Server 在同一區域網路：

    Edge URL:  http://<Edge主機IPv4>:8001
    Cloud URL: http://<Cloud主機IPv4>:8002

在 App 右上角打開情境抽屜，確認 Scenario、Edge URL、Cloud URL，按 SAVE。如果沒有按 SAVE，新設定不應視為已套用。

### 4.2 登入

1. 授予相機權限。
2. 等待臉部框穩定鎖定。
3. IMAGE CONFIDENCE 必須嚴格大於 70；小於或等於 70 時，按鈕會顯示 LOW_CONFIDENCE 並鎖定。
4. 選擇策略：Local-only、Edge-only、Cloud-only、Rule-based、State-based、Smart EdgeOffload、DQN 或 DDQN。
5. 按 LOGIN。
6. 執行期間畫面鎖定並顯示 LOGGING IN...。
7. 成功顯示 LOGIN SUCCESS 與使用者名稱；逾時顯示 LOGIN FAILED: TIMEOUT。

### 4.3 註冊

1. 先確認影像信心分數大於 70。
2. 按 REGISTER。
3. 系統擷取五張正面影像，畫面顯示 CAPTURE 1/5 到 CAPTURE 5/5。
4. 五張影像完成後輸入唯一 User ID。
5. 空白或取消 User ID 會視為註冊中止。
6. 註冊資料會同步送到 Local、Edge、Cloud；三端都成功後才顯示註冊成功。
7. 若臉已存在，會顯示 duplicate face 類型的註冊失敗。

### 4.4 Database 管理

Database 管理的 Local、Edge、Cloud 相同 User ID 視為同一筆資料。刪除前會出現確認；確認後會嘗試同步刪除三端相同 ID。

新交付包的資料庫是空白的。若要備份已註冊資料，請先停止 Docker，再備份：

    node_server/data/edge/
    node_server/data/cloud/

這些資料包含人臉 embedding，應視為敏感資料，不要放到公開 Git repository、雲端硬碟或未加密 USB。

## 5. 網路與 CPU 情境設定

- 畫面左上顯示 CPU 的實際節點讀值。
- 情境抽屜的 CPU 是模擬決策輸入，不會冒充畫面上的實際 CPU。
- Edge／Cloud 的實際 CPU 由容器內 psutil 回報。
- BW、RTT、LOSS 等情境值可由抽屜控制，用來測試策略對網路變化的反應；它們不是實體網卡流量計量器。
- 若要做正式真實網路測量，應另外使用 iperf3、ping／HTTP trace 與封包統計，不能把情境滑桿結果寫成實機測量結果。

## 6. 重現實驗 E1–E5

進入交付包根目錄，建立虛擬環境並設定模組路徑：

    .\.venv\Scripts\Activate.ps1
    $env:PYTHONPATH = "src;."
    python -m edgecloud.cli validate
    python -m unittest discover -s tests -p "test_*.py"

先用 smoke run：

    python -m experiments_v2.run --smoke --output experiments_v2/results/repro_smoke --dqn experiments_v2/results/e1_e5_heterogeneous/checkpoints/dqn.pt --ddqn experiments_v2/results/e1_e5_heterogeneous/checkpoints/ddqn.pt

重新訓練 DQN／DDQN 並使用多個 evaluation seed：

    python -m experiments_v2.run --train --output experiments_v2/results/repro_e1_e5 --seeds 20261128,20261129,20261130,20261131,20261132

若已有 checkpoint，也可以只執行 frozen evaluation：

    python -m experiments_v2.run --output experiments_v2/results/repro_e1_e5 --seeds 20261128,20261129,20261130,20261131,20261132 --dqn experiments_v2/results/e1_e5_heterogeneous/checkpoints/dqn.pt --ddqn experiments_v2/results/e1_e5_heterogeneous/checkpoints/ddqn.pt

輸出包括：

    task_results.csv              每筆 task 的原始結果
    summary.csv                   策略摘要
    plots/                        產生的圖
    statistics/                   seed 統計與信賴區間
    run_manifest.json             seed、checkpoint 與設定紀錄
    config_snapshot.json          本次設定快照

目前交付包已有的九張整理圖在：

    experiments_v2/results/plots_latest_ready/

這些是既有輸出，不代表重新執行後一定得到完全相同的數字；重新執行時應以新的 run_manifest.json 和輸出資料為準。

## 7. E2 真實資料檢查

沒有人臉影像資料時，仍可使用既有 configs/face_benchmark.json 的校準設定跑 simulator；但不能宣稱重新完成真實影像 benchmark。

檢查資料是否存在：

    python -m experiments_v2.e2_dataset_setup --catalog configs/e2_datasets.json --data-root artifacts/face_data --output experiments_v2/results/e2_dataset_inventory

若已依授權取得資料，重新產生校準：

    python -m experiments_v2.face_benchmark --data-home artifacts/face_data --output configs/face_benchmark.json

## 8. 常見問題排查

### health 連不上

    docker compose -f node_server/docker-compose.yml ps
    docker compose -f node_server/docker-compose.yml logs --tail=100 edge
    docker compose -f node_server/docker-compose.yml logs --tail=100 cloud

確認 Docker Desktop 正在執行、port 沒被其他程式占用、Windows Firewall 沒有封鎖。

### App 顯示 Edge／Cloud OFFLINE

依序檢查：

1. 在 Server 本機呼叫 health。
2. 手機 URL 是否填對；同機 BlueStacks 才使用 10.0.2.2。
3. 實體手機是否與 Server 在同一區域網路。
4. TCP 8001／8002 是否允許進入。
5. Scenario 抽屜修改後是否按 SAVE。

### MODEL_UNAVAILABLE

第一次執行人臉 API 時，確認容器可以連外網並等待 InsightFace 模型下載完成。若使用離線或受限網路，必須事先建立含模型快取的 Docker image；目前交付包不把 InsightFace 權重重複放入兩個 image。

### Python 找不到 edgecloud

確認目前在交付包根目錄並執行：

    $env:PYTHONPATH = "src;."

### APK 可以安裝但相機不能用

檢查 Android 設定中的相機權限、BlueStacks 相機來源，以及是否有其他程式占用相機。ADB 若顯示 offline，先重啟模擬器或重新連線 ADB，再執行 adb devices 確認狀態為 device。

## 9. 不應做的事

- 不要把 node_server/data/ 上傳到公開 repository。
- 不要把手機實際人臉影像放進實驗結果資料夾。
- 不要把情境滑桿的 BW／RTT／LOSS 當成真實網卡量測結果。
- 不要只用 smoke run 的結果宣稱正式實驗完成。
- 不要在沒有保存 seed、checkpoint 與 run_manifest.json 的情況下宣稱結果可重現。
