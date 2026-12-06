# FaceLab 人臉辨識系統

FaceLab 使用 React、FastAPI、Python 3.11、PostgreSQL 16 和 InsightFace。建議以 Docker Compose 啟動完整服務。本專案也保留獨立的 CNN 範例，詳見 `face_cnn.py` 和 `FACE_CNN_README.md`。

## 功能

- 上傳影像後偵測人臉、產生 embedding，並支援人臉註冊與 1:1 驗證。
- 使用 ArcFace embedding 計算相似度；相似度門檻可在操作時調整。
- 將樣本、註冊資料及辨識結果存入 PostgreSQL，並提供歷史紀錄與 JSON 輸出。
- 可匯入 LFW 與 WIDER FACE 資料集進行資料瀏覽及測試。

本專案供研究與展示使用；資料集辨識結果不代表所有真實環境下的辨識效能。

## Docker 啟動

先啟動 Docker Desktop，於專案根目錄的 PowerShell 執行：

```powershell
if (-not (Test-Path backend/.env)) { Copy-Item backend/.env.example backend/.env }
New-Item -ItemType Directory -Force data
docker compose --env-file backend/.env up --build -d
```

開啟前端：<http://localhost:8080>

檢查 API：<http://localhost:8080/api/health>

查看狀態或後端日誌：

```powershell
docker compose --env-file backend/.env ps
docker compose --env-file backend/.env logs -f backend
```

停止服務：

```powershell
docker compose --env-file backend/.env down
```

`down` 會保留 PostgreSQL 和模型資料；不要加 `-v`，除非確定要刪除 Docker volumes。第一次啟動時，InsightFace 可能需要下載 `buffalo_l` 模型，所需時間會依網路而異。

## 資料集匯入

影像資料放在 `data/`，例如：

```text
data/
  lfw/Person_Name/Person_Name_0001.jpg
  WIDER_train/images/...
  WIDER_val/images/...
  wider_face_split/wider_face_train_bbx_gt.txt
  wider_face_split/wider_face_val_bbx_gt.txt
```

服務啟動後，在專案根目錄執行：

```powershell
docker compose --env-file backend/.env exec backend python -m app.import_dataset lfw --images lfw
docker compose --env-file backend/.env exec backend python -m app.import_dataset wider --images WIDER_train/images --annotations wider_face_split/wider_face_train_bbx_gt.txt --split train
docker compose --env-file backend/.env exec backend python -m app.import_dataset wider --images WIDER_val/images --annotations wider_face_split/wider_face_val_bbx_gt.txt --split val
```

資料集需自行從其官方來源取得。匯入資料只會新增或更新樣本，不會自動清空既有資料。WIDER FACE 不提供可供身分驗證的個人 ID；LFW 才適合依人物名稱進行驗證測試。

## 本機開發

前端位於 `frontend/`，使用 Vite：

```powershell
cd frontend
npm ci
npm run dev
```

後端位於 `backend/`，需 Python 3.11、依賴套件與可連線的 PostgreSQL。設定 `DATABASE_URL`、`DATASET_ROOT` 和 `MODEL_ROOT` 後，在 `backend/` 啟動：

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

前端開發伺服器會將 `/api` 請求代理到 `localhost:8000`。Docker Compose 設定可作為 PostgreSQL 服務的參考。

## API 與檢查

主要端點包括 `GET /api/health`、`GET /api/datasets`、`GET /api/samples`、`POST /api/detect`、`POST /api/verify`、`POST /api/samples/{id}/detect` 和 `GET /api/history`。

後端測試指令：

```powershell
cd backend
python -m unittest discover -s tests -v
```

## 授權與人臉模型

InsightFace 程式碼授權與預訓練模型權重的授權條件不同。官方預訓練模型主要供非商業研究使用；商業用途請先確認並取得適用授權。資料集也須遵守各自的使用條款。

參考：[InsightFace Python package](https://github.com/deepinsight/insightface/tree/master/python-package)

## Local／Edge／Cloud 卸載模擬

另一個 Android 與 Docker 節點系統的操作方式請見 [`edgecloud_system/README.md`](edgecloud_system/README.md)，首次設定請見 [`edgecloud_system/setup.md`](edgecloud_system/setup.md)。
