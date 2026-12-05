# E1--E5 EdgeCloud 人臉登入卸載實驗

這是目前正式版的實驗入口。人臉登入／註冊已整合進 E1--E5，不另設 E6。

正式比較八種策略：

```text
local, edge, cloud, rule, state, dqn, ddqn, smart_edgeoffload
```

API、futurellm_mec 與 greedy oracle 不列入正式比較。Local／Edge／Cloud 不是同一個模型的不同位置，而是三個端點各自擁有不同大小的模型：

| 節點 | 設備 | 部署模型 | 精度 | 推論框架 | 模擬校準 profile |
|---|---|---|---|---|---|
| Local | ESP32-S3-CAM N16R8 | MFN_S8_V1 | INT8 | ESP-DL | buffalo_sc |
| Edge | 二手 Orange Pi Zero 2 | MobileFaceNet | FP32 | NCNN | buffalo_s |
| Cloud | 二手 HP t630 Thin Client | GhostNet ×1.3 | FP32 | NCNN / ONNX | buffalo_l proxy |

`buffalo_sc`／`buffalo_s`／`buffalo_l` 是目前可取得的 InsightFace/LFW 實測校準 profile，不把校準名稱冒充成最終三端部署模型。Cloud 的 `buffalo_l` 只作 GhostNet×1.3 的品質與延遲 proxy；正式部署仍要在 MFN_S8_V1、MobileFaceNet、GhostNet×1.3 的目標 runtime 上重新量測。

## 五組實驗

1. **E1 正常單人登入**：100 次逐次登入，前 10 次作 warm-up；輸出平均、P95、Deadline 違約率、決策時間與延遲組成。
2. **E2 1:1 人臉驗證品質**：合法／冒用樣本各半；TAR、FRR、FAR 來自 LFW／InsightFace 校準與 held-out pipeline，不放假設性數字；另列系統失敗率。
3. **E3 動態網路適應**：S01 頻寬逐漸下降、S02 突然壅塞、S03 週期性頻寬波動、S04 RTT 波動。四個時間子圖都比較八種策略。
4. **E4 多人負載與飽和**：請求率 0.5、1、2、4、8、12、16 次／秒，含 10% 註冊，找出第一次達到 5% Deadline 違約的負載。
5. **E5 複合異常與恢復**：Edge 忙碌加 Cloud 頻寬下降、Cloud 中斷時離線快取登入、註冊暫存與恢復同步。

## 執行

PowerShell：

```powershell
$env:PYTHONPATH = "src;."
python -m experiments_v2.run --train `
  --output experiments_v2/results/e1_e5_heterogeneous `
  --seeds 20261128,20261129,20261130,20261131,20261132
```

若已經有本版 checkpoint，只重新評估：

```powershell
$env:PYTHONPATH = "src;."
python -m experiments_v2.run `
  --output experiments_v2/results/e1_e5_heterogeneous `
  --seeds 20261128,20261129,20261130,20261131,20261132 `
  --dqn experiments_v2/results/e1_e5_heterogeneous/checkpoints/dqn.pt `
  --ddqn experiments_v2/results/e1_e5_heterogeneous/checkpoints/ddqn.pt
```

Smoke test：

```powershell
$env:PYTHONPATH = "src;."
python -m experiments_v2.run --smoke --output experiments_v2/results/e1_e5_heterogeneous_smoke `
  --dqn experiments_v2/results/e1_e5_heterogeneous/checkpoints/dqn.pt `
  --ddqn experiments_v2/results/e1_e5_heterogeneous/checkpoints/ddqn.pt
```

獨立的 held-out 真實人臉 pipeline 驗證：

```powershell
$env:PYTHONPATH = "src;."
python -m experiments_v2.face_e2e_validation `
  --data-home artifacts/face_data `
  --benchmark configs/face_benchmark.json `
  --output experiments_v2/results/e1_e5_heterogeneous/face_e2e_validation
```

## 輸出

- `task_results.csv`：12 萬筆正式 task-level 策略結果。
- `summary.csv`：每個實驗／策略的平均、P95、違約率、成功率等摘要。
- `plots/`：11 張白話中文圖表；E3 包含動態時間序列與端點選擇比例，E4 包含負載熱圖與排隊時間，E5 包含故障熱圖、Availability 時間序列與 Recovery time。
- `tables_redesigned/`：硬體模型配置、E1、E2、E3 Cloud 選擇、E4 飽和點、E5 恢復和策略適用環境。
- `face_e2e_validation/`：實際執行三種 InsightFace 校準模型的 held-out embedding／template／1:N 結果，不寫原始影像。
- `training_protocol_中文.md`：DQN／DDQN 訓練參數、checkpoint hash 與 frozen-test 說明。
- `config_snapshot.json`、`run_manifest.json`：本次實驗使用的設定、seed、策略、row count 與圖表語意。

這批結果是「實測 LFW／InsightFace 校準 + 離散事件模擬」，不是三個目標硬體的完整實機網路部署測試。正式部署前仍須量測相機 payload、ESP-DL、NCNN、NCNN/ONNX、Qdrant／registry、liveness、timeout 與真實網路。Cloud 的 0.1% packet loss 以可重現的期望重傳倍率計入傳輸時間。
