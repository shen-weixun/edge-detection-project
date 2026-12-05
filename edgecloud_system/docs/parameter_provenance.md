# 參數來源、初始值與校準方法

> **2026-11-30 final revision note**：本檔較後面的歷史校準表保留早期實驗紀錄，不代表目前正式 E1--E5 的設定。正式批次以 `configs/default.json` 與 `experiments_v2/spec.py` 為準：Local=ESP32-S3-CAM N16R8、Edge=二手 Orange Pi Zero 2、Cloud=二手 HP t630 Thin Client；基線 Edge=30 Mbps/5 ms/0% loss、Cloud=20 Mbps/30 ms/0.1% loss，三端背景 CPU=20%，記憶體使用率=30%/30%/20%，硬體與周邊採購上限 NT$2,000。

目前三端的目標部署模型是 MFN_S8_V1、MobileFaceNet、GhostNet×1.3；`buffalo_sc`、`buffalo_s`、`buffalo_l` 只是目前能實際取得並已用 LFW 量測的校準 profile，其中 buffalo_l 是 GhostNet×1.3 的 proxy。容量欄位是模型有效吞吐的 simulation calibration，不等同於硬體理論峰值。相機影像的 controlled simulation payload 是 120 KB；正式部署須用實際 JPEG frame 重新量測。Cloud 0.1% packet loss 以期望重傳乘數 1/(1-loss) 計入傳輸時間，保持每個 seed 可重現。

本文件是報告中說明「為什麼選這些參數」的依據。所有參數先分成三類，避免把研究控制值誤寫成真實測量值。

## 1. 三種參數的定義

### A. 資料校準值

可以由真實 benchmark 或公開 trace 估計，例如：

- background CPU utilization
- RTT、throughput、packet loss
- face embedding inference latency
- service concurrency saturation
- queue arrival/inter-arrival distribution

這些值必須保留資料來源、下載日期、篩選條件、單位、分位數和轉換公式。

### B. 應用需求值

由人臉登入服務的產品需求決定，例如：

- normal login deadline
- urgent login deadline
- 是否允許 fallback
- 本版採 1:N identification；正式產品仍需確認帳號、活體與失敗重試規則

它們不是從 Alibaba 或 Kaggle trace 推導出來的；報告應寫成 application requirement 或 scenario assumption。

### C. 研究控制值

用來刻意分離演算法能力，例如 E1 的「Edge RTT 低但 queue 很長」、E4 的 20% measurement error、E5 的 8x compute stress。這些值的任務是建立可解釋的對照，不是聲稱真實環境中剛好有這個比例。

## 2. Rule 和 State 的參數邊界

### Rule 輸入與參數

Rule 只允許使用目前觀測資料和固定門檻：

| 欄位 | 是否使用 | 理由 |
|---|---|---|
| CPU utilization | 是 | 代表節點目前負載 |
| queue length | 是 | 目前 Rule 直接用離散 queue threshold 做 eligibility |
| estimated wait | 否（State 使用） | Rule 目前不把等待時間連續化，避免把它和 State 混成同一策略 |
| bandwidth | 是 | 決定遠端影像傳輸時間 |
| RTT | 是 | 決定遠端往返固定成本 |
| capacity | 可選 | 只有監控可可靠提供時使用 |
| input/output size | 否（保留擴充） | 目前 Rule 沒有用 payload 連續計算傳輸時間 |
| compute cycles | 否（保留擴充） | 目前 Rule 沒有用 task work 量連續計算完成時間 |
| deadline/slack | 否（保留擴充） | 目前 Rule 以固定門檻和 fallback 作 baseline；deadline filter 由 State 實作 |
| 歷史序列 | 否 | 否則會和 predictive/history policy 混在一起 |
| 未來任務 | 否 | 避免不公平的 future information |

若要做下一版 task-aware Rule，可以擴充成：

```text
feasible(node) =
    observed_cpu <= cpu_limit(node)
    and estimated_wait <= wait_budget(task)
    and estimated_transfer <= transfer_budget(task)
    and estimated_completion <= deadline × safety_factor
```

若多個節點都可行，使用固定 priority order；若沒有節點可行，使用固定 fallback。這樣 Rule 與 State 的差別是：Rule 使用固定條件和固定優先級，State 使用連續成本比較。

### State 輸入與參數

State 使用同一份 observation，但不使用固定優先級：

```text
T(node) = decision_time
        + transmission_time(node, task)
        + queue_wait(node)
        + compute_time(node, task)
```

```text
compute_time = compute_cycles /
               (measured_capacity_cycles_per_s × (1 - background_load))
```

State 選擇 `T(node)` 最小且滿足 deadline 的節點。若沒有任何節點滿足 deadline，選擇預估 T 最小者並記錄 deadline violation。

這個設計和延遲估算型 offloading 研究一致：傳輸、排隊、處理時間都要進入 E2E delay，而不能只看 CPU 或 RTT。[Latency Estimation and Computational Task Offloading](https://apm.eurekamag.com/research/100/113/100113531.php)

## 3. 各參數的來源與目前狀態

| 參數 | 目前程式值 | 報告中的正確身分 | 可接受來源 | 校準方法 |
|---|---:|---|---|---|
| Path distance | Local 0、Edge 1、Cloud 100 km | 距離分層的研究控制值，尚非路由實測 | 實際 endpoint 地理位置、traceroute、RIPE Atlas | 用部署 endpoint 的地理距離與 path RTT 分開記錄 |
| Local/Edge/Cloud capacity | 2e9/5e9/8e9 cycles/s | 研究控制值，尚非實測 | 實際 inference benchmark、MLPerf/硬體規格作交叉參考 | `compute_cycles(model) / measured_inference_seconds` |
| max parallel | 1/2/4 | 研究控制值，尚非服務配置 | 實際 worker concurrency sweep | 取在 deadline miss 或 P95 latency knee 前的最大 concurrency |
| background CPU | 0.05/0.18/0.15 | 校準控制值 | Alibaba Cluster Trace machine/container usage | 依部署角色取 p25/p50/p75 或 p50/p90 壓力組 |
| bandwidth | Local 0、Edge 120、Cloud 30 Mbps | 研究控制值，尚非路徑實測 | M-Lab NDT、Ookla Open Data、RIPE/實地測量 | 以固定地點/網路類型的 p10/p50/p90 建立 low/normal/high |
| RTT | Local 0、Edge 8、Cloud 155 ms | 研究控制值，尚非路徑實測 | RIPE Atlas ping、M-Lab minimum RTT、實地 ping | 以 endpoint-specific p50/p95 建立 normal/congested |
| Rule CPU thresholds | 0.65/0.75/0.85 | 研究控制值 | queueing stability + sensitivity analysis | 先做 0.60–0.95 sweep，再鎖定預先宣告的 threshold |
| Rule queue thresholds | Edge 3、Cloud 8 | 研究控制值 | worker concurrency + service time | 不建議跨硬體固定；優先改成 estimated wait/deadline slack |
| Rule bandwidth thresholds | Edge 8、Cloud 5 Mbps | 研究控制值 | network trace + task size/deadline | 用 required bandwidth formula 取 safety quantile |
| Rule RTT thresholds | Edge 80、Cloud 250 ms | 研究控制值 | RTT trace + task deadline | 用 deadline slack 推導，而不是永久固定 |
| Task input/output size | 100/250/800 KB、4/4/8 KB | 應用 profile 的起始值 | 實際 camera frame/encoding/embedding service logs | 量測 compressed payload p50/p95 |
| compute cycles | 2e8/6e8/2e9 | 模擬 task profile | face model FLOPs/MACs + hardware benchmark | 先定 model，後由實測 latency 反推 effective capacity |
| deadline | 180/220/500 ms | 應用需求/控制 scenario | UX requirement、API SLO、實作 benchmark | 以登入服務的 P95/P99 target 設定 |
| arrival rate | 1.5/10/24 req/s | E2 控制值 | 使用者數、攝影機數、真實 log | 由 traffic model 和實際 access log 校準 |
| state_age | 100/500/1000 ms | E4 控制值 | monitoring interval / timestamp lag | 量測 monitor-to-decision age 的 p50/p95/p99 |
| measurement error | 5/10/20% | E4 sensitivity value | monitor validation data | 由 estimate vs ground truth 的 relative error quantiles 取值 |
| compute multiplier | 0.5/1/2/4/8 | E5 壓力控制值 | model variants / multi-stage verification | 以模型 benchmark 的相對 cycles 校準 |

## 4. 為什麼不能直接用 Kaggle 數值

Kaggle 可以作為探索入口，但不應直接成為報告中唯一的 ground truth，原因是：

1. dataset 可能沒有清楚的 measurement method、sampling bias 或版本固定方式。
2. 網路資料通常是 user-to-test-server，不等於你的 camera-to-edge 或 camera-to-cloud path。
3. CPU trace 的 workload resource usage 不等於 face embedding service 的 model inference capacity。
4. 不同資料集的時間、地區、網路類型與單位可能不同。

較可靠的來源分工是：

- Alibaba Cluster Trace 2018：背景負載與資源競爭；官方文件說明它包含約 4000 台機器、8 天資料，`machine_usage` 有 CPU、memory、network in/out 欄位。[schema](https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/schema.txt)
- M-Lab NDT：全球 TCP throughput、RTT、packet loss，且 CC0、持續更新；適合產生網路分布，不直接宣稱是你的路徑。[NDT dataset](https://www.measurementlab.net/data/ndt/)
- RIPE Atlas：可針對選定 probes/targets 執行 ping、traceroute 等測試；適合建立 endpoint-specific RTT time series。[REST API](https://atlas.ripe.net/docs/apis/rest-api-reference/measurements)
- Ookla Open Data：季度聚合的 fixed/mobile tile，含 download/upload/latency；適合做地區與網路類型 sanity check，不等於單一服務的 path benchmark。[官方 repository](https://github.com/teamookla/ookla-open-data)
- InsightFace/MobileFaceNet：模型選擇、模型大小與 face embedding pipeline 依據；真正 latency 必須在 Local/Edge/Cloud 三個目標環境重跑。[InsightFace model zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md)、[MobileFaceNet paper](https://arxiv.org/abs/1804.07573)

## 5. 建議的校準順序

### Step 1：固定 face model profile 與端點映射

先選三個可比較的 profile，例如：

- Small：InsightFace `buffalo_sc`
- Medium：InsightFace `buffalo_s`
- Large：InsightFace `buffalo_l`

本專案正式映射為：

```text
Local -> Small / buffalo_sc
Edge  -> Medium / buffalo_s
Cloud -> Large / buffalo_l
```

任務的 A/B/C 不再代表端點模型；它們只代表工作量倍率。註冊任務以五個姿勢的批次倍率建模。如此可避免「Cloud 只因同一個小模型跑在較快硬體上而看起來過度有利」的比較偏差。

本次 `configs/face_benchmark.json` 以 LFW 和 CPUExecutionProvider 實際量測三個 model pack 的 inference p50/p95、embedding payload、threshold、FAR/FNMR 與 1:N search；InsightFace 官方 model zoo 的模型大小與研究用途則支撐 profile 分層，但不能代替正式部署硬體 benchmark。

### Step 2：在三個目標環境做 inference benchmark

每個 model、batch size、concurrency、precision 至少測：

- warm-up 30 次
- measurement 200 次以上
- p50、p95、p99 latency
- CPU/GPU utilization
- memory usage
- input/output payload size

由此得到：

```text
effective_capacity(model, node) = compute_cycles(model) / median_latency_seconds
```

### Step 3：量測網路路徑

對 Local→Edge、Local→Cloud 實際 endpoint 測 ping、upload/download throughput、packet loss 和 loaded latency。公開資料只拿來補足時間範圍和 sanity check，不取代實測。

### Step 4：量測背景負載

用 Alibaba trace 的 CPU utilization 分布設計 stress bands，再用實際服務的 idle、normal、busy logs 校準三個節點的 background load。報告必須列出 p25、p50、p75、p90，而不是只列一個平均值。

### Step 5：再固定 Rule thresholds

Rule thresholds 必須在 train/calibration split 上決定。推薦順序：

1. 先用 deadline feasibility formula 排除明顯不可能的節點。
2. 再用 CPU/queue threshold 控制 overload。
3. 以 train split 的 P95 latency 和 deadline miss 約束選 threshold。
4. 鎖定 thresholds 後，test split 不再調整。

### Step 6：做敏感度分析

所有資料校準值都至少做 low/median/high 三組；Rule threshold、deadline、arrival rate、state age 再做 one-factor-at-a-time 或 Latin-hypercube sweep。報告主結果使用預先定義的 calibration value，敏感度圖另外呈現。

## 6. E1–E5 情境和參數的對應

| 情境 | 主要變動參數 | 為什麼需要 |
|---|---|---|
| E1 Local idle but slow | local capacity、CPU | 證明低 CPU 不等於低 completion time |
| E1 Edge low RTT but queued | Edge RTT、estimated wait、parallelism | 證明只看 RTT 會忽略 queue |
| E1 Cloud fast but low bandwidth | Cloud capacity、bandwidth、payload size | 證明運算能力和傳輸瓶頸會互相抵銷 |
| E1 equal CPU, different hardware | capacity | 證明 CPU utilization 必須配合 capacity 解讀 |
| E2 urgent tasks after complex tasks | arrival order、deadline、queue | 驗證當前 action 是否傷害後續 deadline |
| E2 low/medium/high rate | arrival rate、service rate | 找到 queue saturation / break-even region |
| E3 periodic/ramp/burst | background/RTT/bandwidth time series | 分離可預測、漸進、突發變化 |
| E4 stale observation | state_age | 測試監控資料落後造成的錯誤決策 |
| E4 measurement error | relative error | 測試觀測不準確時的 degradation |
| E4 missing bandwidth/capacity | missing mask | 測試 fallback 和 unknown hardware |
| E5 compute multiplier | model cycles | 找出 decision cost 是否值得 |
| E5 API latency | decision_time/API timeout | 直接計算 API 的 net benefit |

## 7. 報告中必須使用的措辭

即使完成本次 LFW/InsightFace 校準，正式部署仍應寫：

> 本研究以 LFW 上的 InsightFace benchmark 建立可重現 face workload，再以 controlled calibration points 分離卸載策略能力；結果不等同於特定相機、地區或硬體的產品保證。正式應用結論仍須以三個部署環境的 face-model、vector database、liveness 與 network measurement 重新校準。

不要寫：

> Edge 的真實頻寬是 40 Mbps、Cloud 的真實 RTT 是 80 ms。

## 8. Rule／State 的文獻與專案背書

這一節把目前程式的每一個決策欄位對到可引用的研究結論。要注意：文獻支持的是「應該觀察哪些因素」與「延遲如何分解」，不是替本專案指定唯一的 CPU、頻寬、RTT 或距離數字。那些精確數字是本 simulator 的 controlled calibration points，必須用敏感度分析與後續實測重新校準。

### 8.1 為什麼 Rule 要看 CPU、queue、bandwidth、RTT

多篇 MEC offloading survey 與 comparison paper 都把 task size、CPU cycles、CPU capacity、bandwidth、channel／network state 與 processing/transmission delay 視為卸載決策的核心因素，而不是只看某一個 CPU 百分比：

- [Computation offloading in mobile edge computing networks: A survey](https://doi.org/10.1016/j.jnca.2022.103366) 將 heuristic、optimization 與 RL 都列為常見卸載路線，並指出 edge 與 remote cloud 的傳輸距離和延遲 trade-off。
- [Computing Offloading Strategy in Mobile Edge Computing Environment: A Comparison between Adopted Frameworks](https://www.mdpi.com/2079-9292/12/4/1005) 將 processing latency 拆成 local execution、傳到 edge、edge processing 與回傳，並明列 task size、bandwidth、channel state、CPU frequency、CPU cycles 等因素。
- [Computation Offloading Strategy in Mobile Edge Computing](https://www.mdpi.com/2078-2489/10/6/191) 同時考慮 task size、computing requirement、server computing power 與 network bandwidth，說明 task attributes 和 server resources 必須一起看。
- [Distributed Task Offloading Optimization With Queueing Dynamics and Interference](https://doi.org/10.1109/JIOT.2021.3063509) 直接把 queueing dynamics 放進 stochastic offloading optimization，支持將 queue／等待時間列為決策狀態。
- [Energy-aware task offloading with deadline constraint in MEC](https://link.springer.com/article/10.1186/s13638-021-01941-3) 使用 transmission、server queue 與 execution time 的 deadline-constrained model，支持「先判斷 deadline feasibility，再選擇」的結構。

因此 `RuleStrategy` 使用下列欄位：

| Rule 欄位 | 程式用途 | 為什麼必要 |
|---|---|---|
| `cpu_util` | 避免把工作送入已接近飽和的節點 | CPU 使用率是負載訊號，但不能獨立代表完成時間 |
| `queue_length` | 先排除明顯排隊過長的節點 | queue 會把目前看似快的節點變成 deadline 失敗 |
| `bandwidth_mbps` | 遠端傳輸最低資格 | input/output payload 越大，低 bandwidth 的懲罰越大 |
| `rtt_ms` | 遠端固定網路成本與資格限制 | edge/cloud 的距離與 backhaul 會造成不同固定延遲 |
| `fallback_order` | 所有欄位不完整或都不合格時仍可做 deterministic decision | 工程系統需要可解釋、可追蹤的退路 |

Rule 刻意不是「找三個地方誰真正最快」：它是可部署、可審查的 reactive baseline，用固定順序檢查 eligibility，再按明確 fallback 行動。這使它能和 `StateCostStrategy` 清楚區分：Rule 比較門檻與順序；State 比較連續的完成時間估計。

### 8.2 Rule 的數值怎麼來，哪些不是文獻常數

| 設定 | 目前值 | 有力依據與正確解讀 |
|---|---:|---|
| `local_cpu_max` | 0.65 | Local 只有 1 個 service slot且是互動端點，因此採較保守 guard。這是 calibration value，不是通用定律。 |
| `edge_cpu_max` | 0.75 | [EdgeCloudSim sample orchestrator](https://github.com/CagataySonmez/EdgeCloudSim/blob/master/src/edu/boun/edgecloudsim/applications/sample_app2/SampleEdgeOrchestrator.java) 提供超過 80% 視為 overloaded 的可追溯參考；本版把 edge guard 設在 75%，讓 80% 附近留給壅塞敏感度測試。 |
| `cloud_cpu_max` | 0.85 | Cloud 有較多平行 slots 與較高 capacity，但本版不讓它在高負載時無限制吸收任務；這是 tier-specific engineering choice。 |
| `edge_queue_max` | 3 | Edge 為 2 slots，以約 1.5 倍 slots 作為較早的壅塞警戒；實務應改成 estimated wait/deadline slack 或以 queue knee 校準。 |
| `cloud_queue_max` | 8 | Cloud 為 4 slots，允許較大的併發緩衝但保留 saturation 情境；同樣是 simulator control value。 |
| `edge_bandwidth_min_mbps` | 8 | Edge nominal 80 Mbps 的 10% eligibility floor，用來避免 payload 傳輸時間失控；不是宣稱 edge 的實際最低頻寬。 |
| `cloud_bandwidth_min_mbps` | 5 | Cloud nominal 35 Mbps 的非零 eligibility floor；由於 cloud RTT 較大，保留低頻寬時的 remote fallback 測試。 |
| `edge_rtt_max_ms` | 80 | Edge nominal 15 ms 的約 5 倍，代表仍可接受但已明顯壅塞的邊界；應用 deadline 校準後可再改。 |
| `cloud_rtt_max_ms` | 250 | Cloud nominal 120 ms 的約 2 倍，保留跨區／backhaul 惡化的可測範圍；不是固定雲端網路規格。 |

精確門檻應在 calibration split 做 sweep，例如 CPU `0.60–0.95`、queue 依 slot 數縮放、RTT/bandwidth 依 deadline slack 推導；鎖定後不得用 test 結果反向調參。這種做法比直接把某篇論文的單一數字搬進來更可辯護。

### 8.3 為什麼 State 要估算完整完成時間

`StateCostStrategy` 的估算式為：

```text
T(node) = estimated_wait_ms + transfer_ms + compute_ms
transfer_ms = RTT + ((input + output) * 8) / (bandwidth * 1,000,000) * 1,000
compute_ms = compute_cycles / (capacity * (1 - cpu_util)) * 1,000
```

這個結構與 [Energy-aware task offloading with deadline constraint in MEC](https://link.springer.com/article/10.1186/s13638-021-01941-3) 的 transmission／queue／execution 分解，以及 [EdgeCloudSim maintainer 對 service time 的說明](https://groups.google.com/g/edgecloudsim/c/g0Dy7f5p9Xw) 一致：service time 不能只寫成 CPU time，還要包含 communication、queue 與 processing。

State 的選擇流程是：

1. 對 local、edge、cloud 都估算一次 `T(node)`。
2. 先保留 `T(node) <= deadline` 的候選。
3. 若有候選，選估計完成時間最小者；若沒有候選，選所有節點中估計最小者並讓 reward 記錄 deadline miss。

這也和 [Edge Server Selection with Round-Robin-Based Task Processing in Multiserver MEC](https://www.mdpi.com/1424-8220/25/10/2973) 以及 [A Comparative Study for Server Selection Schemes in Multiserver MEC](https://ieeexplore.ieee.org/abstract/document/10710290) 的核心觀念一致：候選 server 的 task size、CPU requirement、communication delay、computation delay 與 active/queue state 要一起比較，而不是使用最近節點或單一負載指標。

### 8.4 為什麼 State 使用這些欄位、又不重複加 queue length

| 欄位 | 是否進入 State 公式 | 決策理由 |
|---|---|---|
| input/output size | 是 | 直接決定需要傳輸的 bit 數 |
| compute cycles | 是 | 直接決定運算工作量 |
| deadline | 是 | 用 feasibility filter 避免選必定違約的節點 |
| CPU capacity | 是 | 解釋同樣 CPU utilization 下不同硬體的差異 |
| CPU utilization | 是 | 將 capacity 轉成當下 effective capacity |
| estimated wait | 是 | 直接把 queue 轉為時間，與 E2 的排隊效應接軌 |
| bandwidth / RTT | 是 | 代表遠端 communication cost |
| queue length | 不另加 | 它已經反映在 `estimated_wait_ms`；重複加會 double count。它仍保留在 observation，供 Rule、診斷與未來校準使用。 |
| priority / model profile | 暫不直接加權 | 目前 reward 只有 latency + deadline；優先級若要進 cost 必須先宣告不同 class 的 SLA 權重，否則會偷改研究問題。 |

`state_age_ms`、`measurement_error` 與 `missing_fields` 會放進 observation，但目前 State 不會假裝自己能自動校正它們；E4 讓這些品質問題造成退化，藉此測量「觀測品質對成本估算的敏感度」。下一版可加入 age/error-aware confidence penalty，但那會是新的策略變體，不能和目前 baseline 混在一起。

### 8.5 為什麼目前不放能源、費用、memory、GPU、packet loss

這不是說它們不重要，而是本批研究問題預先限定為「端到端 latency + deadline violation」。Energy-aware offloading 文獻確實常把 energy 與 latency 一起最佳化，但若 simulator 沒有電量、功耗曲線、GPU occupancy、memory pressure、packet-loss trace 或เงินจริง cost model，直接加入 reward 會產生沒有測量基礎的假精確。

因此目前不放入主要 Rule／State decision 的欄位是：

- energy、battery：不是本批 reward，也沒有裝置功耗量測。
- API cost：本批沒有 API 策略，且不應與 latency baseline 混用。
- memory／GPU：目前 node schema 沒有可信的 memory/GPU capacity 與 model placement data。
- packet loss／retransmission：目前 simulator 以 bandwidth + RTT 表示網路，尚未有 packet-level trace。
- migration、cache hit、model warm-up：會改變 service time，但本批尚未建立 placement/cache 狀態機。

這些欄位可以在後續人臉登入實裝加入；加入時應先量測，再把它們列為新實驗因子，而不是事後用結果解釋目前 baseline。

