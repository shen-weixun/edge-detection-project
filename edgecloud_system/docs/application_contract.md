# 人臉註冊/登入接入契約

本文件定義實驗與第二階段 Android 風格本機 Web Demo 共用的應用邊界。Demo 使用瀏覽器相機、FastAPI、InsightFace 與 Qdrant；正式產品仍需另外完成安全與部署審查。

## 1. 正確的應用流程

這個應用是「人臉辨識登入」，不是畫框找出畫面中的人臉。後續服務應拆成：

```text
camera frame
  -> face quality/alignment
  -> pretrained face embedding model
  -> registration template write OR 1:N login similarity search
  -> offloading decision
  -> Local/Edge/Cloud inference
  -> Cloud template store / result
```

臉部偵測/對齊可以是前處理，但產品驗收重點是 embedding、template 建立和身份比對，不是偵測框數量。

## 2. 註冊

目前 Android client 的註冊請求包含五張品質合格的正面影像；畫面只顯示擷取進度，
不要求使用者抬頭、低頭或左右轉動。註冊請求應包含：

- `user_id`（由應用服務產生或驗證）
- 一段或多張品質合格的 face crop/frame
- 每個姿勢的影像與擷取順序
- `embedding_model_version`
- `embedding_dim`
- `capture_quality`
- `template_store = cloud`

Local/Edge/Cloud 固定執行不同規模的 embedding model：Local=`buffalo_sc`、Edge=`buffalo_s`、Cloud=`buffalo_l`。註冊會為三種模型各建立一組 template namespace，Cloud 是 canonical primary，Local/Edge 是可離線使用的備份 replica。原始影像不寫入 outbox；Cloud 不可用時只暫存 embedding，狀態必須是 `PENDING_SYNC`，不能直接宣稱 Cloud 註冊完成。

## 3. 登入（本版採 1:N Identification）

登入請求至少要記錄：

- capture timestamp
- endpoint 與 endpoint model profile/version
- registry replica：cloud/local/edge
- input frame size and compressed payload size
- embedding inference time
- Cloud template registry search time
- top-1 identity, similarity score and threshold decision
- offloading decision and network/device snapshot
- end-to-end latency and success/failure reason

目前正式 workload 使用 InsightFace `buffalo_sc`、`buffalo_s`、`buffalo_l`，並以 LFW benchmark 量測 embedding inference 與 1:N search profile。登入必須使用和 endpoint 相同的 model namespace；不能把不同模型版本的 embedding 直接混比。註冊與登入的 UI Demo 會把 endpoint model、replica、同步狀態和離線狀態列入結果。

## 4. 安全與隱私邊界

- 原始影像與 embedding 是敏感資料，不應寫入實驗 CSV。
- 實驗資料只保存匿名 task id、尺寸、模型 profile、延遲與策略結果。
- Cloud template store 應透過 authenticated service interface 存取。
- API/LLM 決策 prompt 不應包含原始影像、embedding、user id 或可識別個資；只傳遞經過最小化的狀態特徵。
- 相似度 threshold、liveness/anti-spoofing 與帳號鎖定策略屬第二階段安全需求，不能由卸載策略自行決定。

## 5. 尚待第二階段確認的產品決策

目前 Demo 已提供以下可替換的實作，但尚未視為正式產品決策：

- Cloud vector database：預設為 qdrant-client persistent local mode，也支援 `EDGE_CLOUD_QDRANT_URL` 連線到本機 Qdrant service。
- InsightFace model pack 的正式商用授權；目前模型包只作非商業研究 benchmark。
- similarity threshold、liveness 和失敗重試規則。

Demo 的註冊同步狀態包括 `SYNCED`、`DEGRADED`、`PENDING_SYNC` 與 `FAILED`。Cloud 不可用時可使用已存在的 Local/Edge replica 做離線 1:N；若該端點沒有完整 replica，登入應失敗而不是把 Cloud 故障誤判為 no-match。

Demo 的 UI/API 已建立，但上述項目仍會改變資料庫查詢延遲、隱私風險和註冊/登入 acceptance criteria，正式部署前必須單獨確認。

