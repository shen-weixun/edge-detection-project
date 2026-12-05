# 策略實作與訓練白話說明

本文件回答兩件事：DQN／DDQN 到底怎麼訓練，以及 Rule／State 的設計為什麼有研究依據。要先分清楚「文獻支持的模型結構」和「本專案為了可重現而設定的數字」：前者可以引用，後者仍要透過 sensitivity analysis 和實際部署 benchmark 校準。

## 1. 本批正式比較

```text
local, edge, cloud, rule, state, dqn, ddqn, smart_edgeoffload
```

local 保留作為離線／隱私固定基準；greedy oracle、API、futurellm_mec、E6 不在本批正式結果中。

本版端點模型是異質的：Local 目標部署為 MFN_S8_V1、Edge 為 MobileFaceNet、Cloud 為 GhostNet×1.3；模擬使用 buffalo_sc／buffalo_s／buffalo_l 作為可追溯的 InsightFace/LFW 校準 profile，其中 buffalo_l 是 Cloud 目標模型的 proxy。這兩組名稱不能混為同一件事。

## 2. DQN 和 DDQN 的共同訓練流程

每一個訓練 episode 都是一段只用於訓練的工作負載。流程如下：

1. 建立相同的 local／edge／cloud simulator。
2. 產生每秒約 6、10、18 或 24 個 task 的混合 workload；訓練輪次交替使用平衡、edge 壅塞、cloud 壅塞、突發與觀測誤差 profile，不把 E4 的測試組合和 E5 的 held-out seed 放入訓練。節點 profile 另外標記 Local 0 km、Edge 1 km、Cloud 100 km。
3. 任務到達時，simulator 產生 observation。
4. observation 目前是 65 維：task 的 input size、output size、nominal compute cycles、deadline、priority，加上三個端點各自的模型 compute cycles／模型品質，以及三個節點各自的 CPU、queue、estimated wait、bandwidth、RTT、capacity、packet loss、state age、measurement error，以及 missing mask。Face task 固定使用 Local=small/buffalo_sc、Edge=medium/buffalo_s、Cloud=cloud_light/buffalo_l proxy 作為三端異質模型的校準代理。
5. agent 用 epsilon-greedy 選擇 `local`、`edge` 或 `cloud`；Local 同時是 RL action 與正式的固定離線基準。
6. simulator 執行 action，回傳 reward 和下一個 observation。
7. 把 `(state, action, reward, next_state, done)` 放進 replay buffer。
8. buffer 累積到 warm-up 數量後，每一步抽一個 mini-batch 更新 online Q-network。
9. 每隔固定步數把 online network 的權重複製到 target network。
10. 訓練結束只儲存 checkpoint；測試 E1–E5 時不再更新梯度，避免測試資料洩漏。

目前預設訓練參數：

| 參數 | 值 | 白話意義 |
|---|---:|---|
| episodes | 200 | 看 200 段訓練工作負載 |
| tasks per episode | 64 | 每段工作負載有 64 個 task |
| replay capacity | 20,000 | 保留最近的經驗 |
| batch size | 64 | 每次用 64 筆經驗更新 |
| warmup steps | 500 | 先累積經驗，避免一開始資料太少 |
| gamma | 0.98 | 不只看現在，也重視後續 queue 影響 |
| learning rate | 5e-4 | Adam 更新步幅 |
| target update | 每 250 steps | 固定 target，降低訓練震盪 |
| epsilon | 1.0 → 0.05 | 從大量探索逐漸轉為利用已學到的策略 |
| hidden layers | 128、128 |兩層 fully-connected network |
| seed | 20261128 | 讓訓練可重跑 |

Reward 主要是：

```text
reward = -end_to_end_seconds
         - 8.0       if deadline miss
         - 20.0      if destination failure
```

因此 agent 不只是追求 CPU 看起來低，而是學習「這次選擇會不會讓目前 task 或後面的 queue 變慢」。

模型差異的處理方式是：A/B/C 只代表 workload complexity multiplier；真正選擇 action 後，simulator 會以該端點的 model profile 取對應 cycles、payload、database profile 與品質欄位。因此 DQN/DDQN 若選 Cloud，實際不是把同一個小模型送到 Cloud，而是付出 Cloud 端較大模型 profile 的運算成本。

## 3. DQN 怎麼更新

DQN 有一個 online network 和一個較慢更新的 target network。Online network 輸入 observation，輸出三個 action 的 Q-value：

```text
Q(s, local), Q(s, edge), Q(s, cloud)
```

對一筆 replay 經驗，DQN 的 target 是：

```text
y = reward + gamma * max_a Q_target(next_state, a)
```

意思是：下一個狀態中，直接挑 target network 認為價值最高的動作。Online network 再讓自己的 `Q(state, action)` 靠近這個 target。

DQN 的優點是簡單、容易實作；問題是「選最大值」和「評估最大值」都使用同一個 target network，當 Q-value 有估計誤差時，容易把偶然偏高的動作當成真的最好，造成 overestimation。

## 4. DDQN 怎麼更新

DDQN 保留同樣的 observation、action、replay buffer、network 結構與 reward，唯一核心差異是 target 的計算方式：

```text
best_action = argmax_a Q_online(next_state, a)
y = reward + gamma * Q_target(next_state, best_action)
```

白話來說：

- online network 負責回答「我想選哪一個 action？」
- target network 負責回答「這個 action 的價值是多少？」

選擇和評分被拆開，能降低同一個估計誤差被重複放大的問題。這個設計來自 Double Q-learning；[van Hasselt、Guez、Silver 的 Double Q-learning 論文](https://doi.org/10.1609/aaai.v30i1.10295)正是用來處理 DQN 的 overestimation。DQN 的 replay buffer、target network 與 end-to-end deep Q-learning 基礎則可引用 [Mnih et al.](https://doi.org/10.1038/nature14236)。Edge computing 中使用 DDQN 做 task orchestration 也有 [DeepEdge](https://arxiv.org/abs/2110.01863) 這類研究先例。

要注意：DDQN 不代表一定比 DQN 平均延遲低。它只是在 target 計算上降低高估風險；最後性能還要看 workload、state representation、reward、訓練量和測試環境。

## 5. 為什麼 DQN 與 DDQN 要用完全相同的訓練條件

如果 DQN 和 DDQN 使用不同 task、不同 seed 或不同 episode 數，就無法知道差異是來自演算法，還是來自訓練資料。因此本專案：

- 使用同一個 workload factory。
- 使用同一個 observation 維度。
- 使用同一個 reward、gamma、learning rate、batch size 和 target update interval。
- 只改 target calculation。
- E1–E5 測試時使用相同 task sequence。
- 測試時兩者都 `explore=False`，不再更新權重。

所以訓練曲線可以直接放在同一張圖，性能也可以直接比較。

## 6. Rule 是怎麼來的

Rule 是 reactive heuristic，不是學習器，也不是計算所有節點真正完成時間後取最小。它按照固定順序判斷：

```text
1. local 通過 CPU 和 queue 門檻 → local
2. edge 通過 CPU、queue、bandwidth、RTT → edge
3. cloud 通過 CPU、queue、bandwidth、RTT → cloud
4. 都不通過 → edge → local → cloud fallback
```

選 CPU、queue、bandwidth、RTT 的原因是，MEC offloading 研究普遍把「任務工作量、伺服器能力、網路傳輸和排隊」一起視為 completion time 的來源：[MEC offloading survey](https://doi.org/10.1016/j.jnca.2022.103366)、[offloading framework comparison](https://www.mdpi.com/2079-9292/12/4/1005)、[MEC computation offloading strategy](https://www.mdpi.com/2078-2489/10/6/191)。Queue 不是附加細節；deadline-constrained offloading 研究會把 server queue 和 execution time 明確寫進 deadline feasibility：[deadline-constrained MEC](https://link.springer.com/article/10.1186/s13638-021-01941-3)。

目前校準門檻：

```text
local CPU <= 0.65 and queue <= 1
edge  CPU <= 0.75 and queue <= 3 and bandwidth >= 8 Mbps and RTT <= 80 ms
cloud CPU <= 0.85 and queue <= 8 and bandwidth >= 5 Mbps and RTT <= 250 ms
```

其中 edge 的 80% 有一個很直接的開源專案參考：[EdgeCloudSim sample orchestrator](https://github.com/CagataySonmez/EdgeCloudSim/blob/master/src/edu/boun/edgecloudsim/applications/sample_app2/SampleEdgeOrchestrator.java) 用 utilization-based policy，把 edge server 超過 80% 視為 overloaded。

但必須誠實區分：

- `edge_cpu_max=0.75` 仍以 EdgeCloudSim 的 80% overload 例子作參考，但提前保留壅塞安全邊界。
- `local_cpu_max=0.65` 是因為 local 只有 1 個 service slot，採較保守的安全線。
- `cloud_cpu_max=0.85` 讓 cloud 保有容量優勢，但不會在高負載時無限制吸收任務。
- queue 3／8 是依 edge 2 slots、cloud 4 slots 設定的研究控制點。
- bandwidth 8／5 和 RTT 80／250 是相對 nominal network profile 的 eligibility floor，不是某個地區的真實網路規格。

所以文獻可信的是「這些變數應該被考慮」以及「threshold policy 可以作為 baseline」；精確數字仍是本研究的 calibration value，必須在 calibration split 做 sweep，不能把它寫成普遍定律。

## 7. State 是怎麼來的

State 是一個明確的 state-aware cost baseline。它不使用未來資料，也不訓練。它對每個候選節點估算：

```text
estimated_latency = estimated_wait
                  + transfer_time
                  + compute_time
```

遠端 transfer：

```text
transfer_time = RTT
              + ((input_size + output_size) × 8 / bandwidth) × 1000
```

compute：

```text
compute_time = endpoint_compute_cycles(action)
             / (capacity_cycles_per_second × (1 - CPU_utilization)) × 1000
```

接著先過 deadline：

1. 如果有節點估計能在 deadline 內完成，只在這些節點中選最快。
2. 如果沒有節點符合 deadline，選估計最快者，並讓 simulator 記錄 deadline violation。

這個設計可信的原因，不是某一篇論文定義了名叫 `StateCostStrategy` 的標準演算法，而是它重現了多篇研究共同使用的延遲分解：transmission、queue／waiting、execution。EdgeCloudSim 也把 communication delay、queue waiting 和 computation delay 分開記錄；其官方 GitHub 專案可作為 simulator 結構參考：[EdgeCloudSim](https://github.com/CagataySonmez/EdgeCloudSim)。多伺服器選擇研究也比較 task size、CPU requirement、communication delay、computation delay 與 active tasks，而不是只看最近的 server：[multiserver server selection](https://ieeexplore.ieee.org/abstract/document/10710290)。

State 目前使用的欄位：

| 欄位 | 用途 |
|---|---|
| input/output size | 算傳輸資料量 |
| endpoint model cycles | 依 Local／Edge／Cloud 對應模型算任務工作量 |
| deadline | 做 feasibility filter |
| capacity | 區分不同硬體 |
| CPU utilization | 估算剩餘可用能力 |
| estimated wait | 直接表示 queue 會等多久 |
| bandwidth / RTT | 算遠端網路成本 |

`queue_length` 沒有再加進公式，是因為它已經反映在 `estimated_wait_ms`；再加一次會 double count。`priority` 和模型品質目前保留在 task／observation，但沒有自行加權，因為本批 reward 只有 latency 和 deadline；模型 cycles 則是實際 cost 的必要輸入。若要讓急件有不同權重，必須另定 SLA reward，不能默默混入 baseline。

目前不放 energy、API cost、memory、GPU、packet loss、model cache 和 migration，原因是本批研究問題限定為 latency + deadline，而且 simulator 尚未有可靠的功耗、GPU、packet-level 或 cache measurement model。加入沒有量測基礎的欄位，反而會讓報告看起來精確但不可驗證。

## 8. 如何執行

只執行 E1–E5、使用既有 checkpoint：

```powershell
$env:PYTHONPATH = "src;."
python -m experiments_v2.run --output experiments_v2/results/e1_e5_calibrated_ddqn
```

重新訓練 DQN 和 DDQN 後再執行：

```powershell
$env:PYTHONPATH = "src;."
python -m experiments_v2.run --train --output experiments_v2/results/e1_e5_calibrated_ddqn
```

`--train` 會在輸出資料夾產生：

- `checkpoints/dqn.pt`
- `checkpoints/ddqn.pt`
- `checkpoints/training_history.json`
- `checkpoints/training_history.csv`
- `plots/v3_dqn_ddqn_training_reward.png`
- `plots/v4_overall_bar_ci.png`
- `plots/v4_normalized_latency_heatmap.png`
- `plots/v4_latency_rank_heatmap.png`
- `plots/v4_latency_ecdf.png`

