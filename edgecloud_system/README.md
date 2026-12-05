# EdgeCloud 人臉登入系統交付包

這個資料夾是可移交的完整版本，包含：

- `android/`：Android LocalFaceEngine、相機預覽、策略選擇、登入／註冊 UI，以及可直接安裝的 debug APK。
- `node_server/`：Edge／Cloud 共用的 FastAPI Docker Server、角色設定與空白資料目錄。
- `src/`、`experiments_v2/`、`configs/`、`tools/`、`tests/`：SimPy、DQN／DDQN 與 E1–E5 實驗程式。
- `experiments_v2/results/plots_latest_ready/`：目前整理好的實驗圖表。
- `docs/DELIVERY_GUIDE.md`：從安裝、下載、部署、連線到實驗重現的完整說明。

## 先看哪裡

請先閱讀：

```text
docs/DELIVERY_GUIDE.md
```

最短啟動順序是：

```powershell
docker compose -f node_server/docker-compose.yml up -d --build
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8002/health
```

接著安裝：

```text
android/apk/EdgeCloudFaceLogin-debug.apk
```

若 BlueStacks 與 Docker 在同一台 Windows 電腦，App 預設連線：

```text
Edge  = http://10.0.2.2:8001
Cloud = http://10.0.2.2:8002
```

## 重要資料範圍

本交付包不包含：

- 原工作區已註冊的人臉 embedding 資料庫。
- LFW、OODFace、CPLFW 或其他原始人臉影像資料集。
- Python 快取、Android Gradle 快取與編譯中間檔。

`node_server/data/edge` 與 `node_server/data/cloud` 是空白資料目錄。第一次註冊後，新的 template 會寫入這兩個目錄。

完整安裝需求、下載位置、資料庫注意事項與重現指令請看 `docs/DELIVERY_GUIDE.md`。
