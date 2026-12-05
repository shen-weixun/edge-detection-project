# EdgeCloud 人臉登入卸載：最終 E1--E5 設計

## 1. 研究主軸

研究問題不是單純問「誰平均最快」，而是拆成五個可驗證問題：

| 實驗 | 白話問題 | 主要輸出 |
|---|---|---|
| E1 | 正常環境下誰最快？策略自己花多久？ | 平均、P95、違約率、決策時間、延遲組成 |
| E2 | 三種模型的臉部驗證品質如何？ | TAR、FRR、FAR、系統失敗率、held-out pipeline |
| E3 | 網路變差或 RTT 波動時，誰能及時避開 Cloud？ | 四張時間折線、Cloud 選擇比例、恢復前後延遲 |
| E4 | 多人同時登入時，何時開始飽和？ | 負載熱圖、5% Deadline 違約臨界點 |
| E5 | Cloud 中斷、Edge 忙碌、註冊暫存時系統能否繼續工作？ | 複合異常熱圖、離線登入、待同步比例、系統失敗率 |

正式策略是 `local`、`edge`、`cloud`、`rule`、`state`、`dqn`、`ddqn`、`smart_edgeoffload`。API、futurellm_mec、greedy oracle 不混入本批，避免外部服務延遲或不可部署的全知資訊改變比較基準。

## 2. 硬體、網路與模型

| 節點 | 設備 | 核心／時脈 | 記憶體 | 最大並行 | 起始 CPU | 基線 RTT | 基線頻寬 | 距離 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Local | ESP32-S3-CAM N16R8 | 2／0.24 GHz | 8 MB PSRAM + 512 KiB SRAM | 1 | 20% | 0 ms | 不適用 | 0 km |
| Edge | 二手 Orange Pi Zero 2 | 4／1.5 GHz | 1 GB DDR3 | 2 | 20% | 5 ms | 30 Mbps | 1 km |
| Cloud | 二手 HP t630 Thin Client | 4／2.0--2.2 GHz | 4 GB DDR4 | 3 | 20% | 30 ms | 20 Mbps | 100 km |

模型不是同一個模型搬到三個地方，而是端點固定綁定不同規模：

| 節點 | 目標部署模型 | 精度／大小 | runtime | 模擬校準 profile |
|---|---|---|---|---|
| Local | MFN_S8_V1 | INT8／約 1.2 MB | ESP-DL | buffalo_sc |
| Edge | MobileFaceNet | FP32／約 4.7 MB | NCNN | buffalo_s |
| Cloud | GhostNet ×1.3 | FP32／約 20 MB 級 | NCNN／ONNX | buffalo_l proxy |

校準 profile 是現有 InsightFace/LFW 實測來源；它們只負責提供可追溯的推理時間與辨識品質分布，不能被誤寫成目標三端已完成實機部署。`tables_redesigned/硬體與模型配置.md` 會保留這個區分。

### 為什麼這些欄位要保留

- CPU 核心、有效運算容量與最大並行：決定服務 slot、排隊與飽和點。
- CPU 使用率、等待佇列：直接影響現在選哪一端，以及是否會把工作推進更長的 queue。
- 頻寬與 RTT：遠端人臉影像要先傳出去，RTT 會直接加到端到端延遲；S01--S04 也只改變其中一部分，才能解釋原因。
- 輸入影像大小與 embedding payload：若只用 3 KB 的校準 artifact，頻寬變化幾乎看不出來；本版用固定 120 KB JPEG frame 作為受控模擬值，正式部署仍應換成相機實測值。
- 模型 compute cycles、精度、weight size：三端模型不同，若不寫入 task，就無法解釋 Cloud 為何有較高運算負擔。
- state age、measurement error、missing field：為後續觀測品質實驗保留介面，但本版核心 E3 先聚焦網路時間變化。
- 註冊／登入 operation、registry size、offline cache：把人臉應用與卸載策略接起來。

能源與費用保留在設定與輸出擴充空間，不放進主要 reward，避免研究主軸從 latency/deadline 漂移。

## 3. 模擬與 reward

每個 task 在 `arrival_ms` 到達。策略先觀察節點狀態，再消耗自己的決策時間，然後進入傳輸、排隊、模型推論與 registry 後處理。

```text
transfer_ms = RTT + (input_bytes + output_bytes) * 8 / bandwidth_bps * 1000
compute_ms  = endpoint_model_cycles /
              (effective_capacity * (1 - background_load)) * 1000
```

```text
end_to_end_ms = capture + decision + transfer + queue
                + model_compute + registry_or_sync + response
```

主要 reward：

```text
reward = -end_to_end_seconds
         - 8.0  if deadline miss
         - 20.0 if destination unavailable
```

這個 reward 讓策略同時在意當前延遲、deadline 和後續 queue；能源、API 費用不混入主 reward。

## 4. 策略如何形成

### Rule

Rule 是可審查的 reactive heuristic，不是 oracle。它依序檢查 Local、Edge、Cloud 的 CPU、queue、頻寬和 RTT 門檻，最後使用 fallback。這些欄位對應 edge offloading 文獻常見的 resource availability、communication delay、queue/deadline constraint；但門檻數字是本專案的 predeclared calibration point，不是某一篇論文宣稱的通用常數。

目前門檻：Local CPU 70%、Edge CPU 80%、Cloud CPU 90%；Edge queue 4、Cloud queue 12；Edge 至少 10 Mbps、RTT 100 ms；Cloud 至少 5 Mbps、RTT 250 ms。門檻在 test 結果產生前固定，不能看完 test 再調。

### State

State 是明確的 current-state cost baseline，不宣稱是某一篇論文的 exact reproduction。它對每個候選端點估算：

```text
estimated_latency = estimated_wait + transfer + model_compute
```

若有候選端點估計能在 deadline 內完成，先在可行集合中選最快；若全都不可行，才選估計最快者。它不看未來，也不學習長期策略，所以可用來回答「只靠即時成本估算是否已經足夠」。

## 5. 五組實驗細節

### E1：正常單人登入

100 次固定影像、固定使用者、逐次到達的 login；前 10 次是 warm-up，主統計排除 warm-up。五個 evaluation seed、初始 CPU 20%、Edge 30 Mbps/5 ms、Cloud 20 Mbps/30 ms/0.1% packet loss。這組避免併發，專門回答正常環境基準與決策成本。

### E2：1:1 人臉驗證品質

合法與冒用樣本各半。TAR、FRR、FAR 的來源是 `configs/face_benchmark.json` 的 LFW/InsightFace calibration，以及另外執行的 held-out real embedding/template score-pair pipeline；1:N Top-1 只作補充，不放簡報假設值。系統層另列 timeout、destination failure、TCAR 可在後續加上。

要分清兩件事：模型本身拒絕冒用者是正確結果，不叫 system failure；只有 timeout、不可達或 simulator execution failure 才叫系統失敗。

### E3：S01--S04 動態網路

四個情境共用 240 秒時鐘與相同登入任務流：

1. S01：Edge 由約 30 Mbps 降到約 2 Mbps，Cloud 由約 20 Mbps 降到約 1 Mbps。
2. S02：中段突然壅塞，Edge／Cloud 頻寬接近不可用，再恢復。
3. S03：240 秒內出現三個週期的頻寬高低波動。
4. S04：頻寬固定，只讓 RTT 出現三次尖峰。

這四個情境的 x 軸是真實時間，所以使用折線；每個子圖包含八種策略，另以 CSV 表格回答 Cloud 選擇比例。

### E4：多人負載與飽和

請求率為 0.5、1、2、4、8、12、16 次／秒，含 10% register。這組情境有順序，但多條折線容易重疊，因此正式圖改用「策略 × 請求率」的平均延遲與 Deadline 違約熱圖；表格找第一次違約率達 5% 的請求率。

### E5：複合異常、離線快取與恢復

包含 Edge 忙碌加 Cloud 頻寬下降、Cloud 中斷但允許 Local／Edge cache 驗證、註冊先寫入本地／Edge 後等待 Cloud 同步。`registry_sync_pending` 會獨立輸出，不能把「已暫存」誤寫成「Cloud canonical 已完成」。

## 6. DQN／DDQN protocol

兩者使用相同 65 維 observation、三個 action、workload factory、200 episodes、每 episode 64 tasks、replay buffer 20,000、batch 64、gamma 0.98、learning rate 5e-4、target update 250 steps。唯一演算法差異是 target：

```text
DQN:  y = r + gamma * max_a Q_target(next_state, a)
DDQN: a* = argmax_a Q_online(next_state, a)
      y = r + gamma * Q_target(next_state, a*)
```

訓練後 checkpoint freeze；E1--E5 禁止 gradient update。正式批次使用一組訓練 seed、五個獨立 evaluation seed；若要研究 training initialization variance，還需另訓練多組 checkpoint。

## 7. 圖表原則

- E1：長條圖，直接看排名與決策成本。
- E2：TAR／FRR／FAR 與 system failure 長條圖。
- E3：只有真正有時間順序的 S01--S04 使用折線。
- E4：請求率矩陣使用熱圖。
- E5：異常情境矩陣使用熱圖。
- 所有策略固定高辨識度顏色，完整數值仍留在 CSV。

## 8. 主要參考

- Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015：DQN replay buffer 與 target network。
- van Hasselt, Guez, Silver, *Deep Reinforcement Learning with Double Q-learning*, AAAI 2016：Double DQN 的選擇／評估拆分。
- *DeepEdge: A Deep Reinforcement Learning based Task Orchestrator for Edge Computing*：以 DRL/DDQN 處理動態 edge task orchestration。
- *Optimized Computation Offloading Performance in Virtual Edge Computing Systems via Deep Reinforcement Learning*：時變通信條件下的卸載決策。
- *A Multi-User Tasks Offloading Scheme for Integrated Edge-Fog-Cloud Computing Environments*：多使用者、queue、deadline 敏感的邊緣／雲端模型。

Rule 與 State 的欄位是根據這些工作普遍使用的延遲、資源、queue、deadline、通信狀態整理出的可解釋 baseline；具體門檻與容量仍是本研究 predeclared calibration，必須由 sensitivity 與目標硬體實測支持，不能假裝成文獻固定常數。
