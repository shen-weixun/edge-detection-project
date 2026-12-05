# 實驗圖表目錄

圖表由 `src/edgecloud/plotting.py` 產生，來源是 task-level CSV，不直接讀取模擬器
內部狀態。這樣可以讓圖表在固定結果檔上重跑，也避免繪圖程式偷偷使用未觀測的
未來資訊。

## 共通圖表

| 檔案 | 圖型 | 用途 |
|---|---|---|
| `00_strategy_overview.png` | 四格 bar chart | 比較平均 latency、P95、deadline miss、decision overhead |
| `01_latency_cdf.png` | CDF 折線 | 比較整體 latency 分布與 tail behaviour |
| `02_latency_boxplot.png` | boxplot | 顯示 median、四分位距與長尾差異 |
| `03_component_breakdown.png` | stacked bar | 分解 decision、transfer、queue、compute 時間 |
| `04_action_mix.png` | 100% stacked bar | 顯示各策略選 local/edge/cloud 的比例 |
| `*_scenario_metrics.png` | 雙面板折線 | 顯示各 scenario 的 latency 與 deadline miss |
| `*_latency_heatmap.png` | heatmap | 快速找出 strategy × scenario 的高延遲區域 |

## 正式 E1–E5 圖表

- E1：`e1_scenario_metrics.png`、`e1_latency_heatmap.png`；用來檢查 CPU、頻寬、
  RTT、task size 衝突時的決策品質。
- E2：`e2_load_phase_lines.png`；用 workload order 與 low/medium/high load 檢查
  queue saturation。
- E3：`e3_task_latency_traces.png`；沿 task order 比較 periodic、ramp、burst、
  random walk 等時間變化。
- E4：`e4_robustness.png`；比較 stale、measurement error、missing fields 與
  compound anomaly。
- E5：`e5_compute_scaling.png`；檢查 compute multiplier 增加時 latency 與 deadline
  miss 的變化。

## 探索性 sweep 圖表

- `sweep_e1_boundary_A.png`、`sweep_e1_boundary_C.png`：edge bandwidth × cloud
  RTT decision-boundary heatmap。
- `sweep_e2_load_rate.png`：arrival rate × workload order。
- `sweep_e3_trace_rate.png`：trace mode × request rate。
- `sweep_e4_observation_heatmap.png`：state age × relative error；固定 missing=`none`
  以隔離 stale/noisy state 的效果。
- `sweep_e5_api_break_even_latency.png`、`sweep_e5_api_break_even_miss.png`：API
  相對 State 的 latency／deadline miss 差值；正值表示 API 較差。
- `sweep_boundary_random_scatter.png`：random multi-factor samples 的網路與 compute
  邊界探索。

## 產生方式

```powershell
$env:PYTHONPATH = "src"
python -m edgecloud.cli plot `
  --input results/full-simpy/task_results.csv `
  --summary results/full-simpy/summary.csv `
  --output results/full-simpy/plots-complete
```

輸出資料夾中的 `plot_manifest.json` 是圖表清單與用途的機器可讀版本；
`README.md` 則是簡短索引。圖表是 descriptive artifacts，正式論文仍須使用
固定 seed、預先指定的統計方法與校準後的實測參數。
