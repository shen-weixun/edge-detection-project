# E1--E5 實驗重現：必要程式與資料

這份清單只保留重現正式 E1--E5 與 DQN／DDQN 所需的程式、設定和資料。`results/`
裡的 PNG、CSV、報告是輸出，不是重新執行的必要輸入。

## 一、必要檔案

```text
pyproject.toml
requirements.txt
configs/default.json
configs/face_benchmark.json
configs/e2_datasets.json
src/edgecloud/
experiments_v2/__init__.py
experiments_v2/spec.py
experiments_v2/run.py
experiments_v2/research_reporting.py
experiments_v2/redesigned_plots.py
experiments_v2/redesigned_tables.py
experiments_v2/e2_dataset_setup.py
experiments_v2/face_benchmark.py
experiments_v2/face_e2e_validation.py
tests/
```

其中：

- `src/edgecloud/core.py` 是 SimPy 離散事件模擬、佇列、傳輸與運算時間。
- `src/edgecloud/workloads.py` 與 `experiments_v2/spec.py` 產生 E1--E5 workload。
- `src/edgecloud/strategies.py` 是固定節點、Rule、State、Smart、DQN、DDQN 決策。
- `src/edgecloud/rl.py` 與 `src/edgecloud/runner.py` 負責訓練和 frozen checkpoint 評估。
- `src/edgecloud/analysis.py`、`src/edgecloud/plotting.py` 與
  `experiments_v2/*plots*.py` 產生摘要、表格和圖。
- `configs/default.json` 固定 seed、端點模型校準、reward 與 DQN／DDQN 參數。
- `configs/face_benchmark.json` 是已產生的 face model calibration；它不是 DQN 的
  影像訓練集。

## 二、DQN／DDQN 是否需要人臉影像

不需要。DQN／DDQN 的 observation、action、reward 都由虛擬 workload 與 SimPy
環境產生；它們學的是「在目前 CPU、queue、BW、RTT、loss、deadline 等狀態下選哪個
節點」。因此只做 E1、E3、E4、E5 的決策實驗時，不需要下載 LFW、OODFace 或任何人臉
圖片。

E2 的模型品質校準與額外的真實 InsightFace pipeline 是另一個資料需求：

```text
artifacts/face_data/
  lfw/
  oodface_lfw_c/
  cplfw/       （若要跑該條件）
  rmfrd/       （若要跑該條件）
```

缺少這些資料時，`configs/face_benchmark.json` 仍可支援正式 simulator 的 frozen
calibration，但不能宣稱已完成新的真實影像 benchmark。

## 三、建立 Python 環境

PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src;."
python -m edgecloud.cli validate
python -m unittest discover -s tests -p "test_*.py"
```

若只要跑不含 InsightFace／OpenCV 的核心 smoke test，可依照 `pyproject.toml` 的
基本依賴安裝；正式 face benchmark 則需完整 `requirements.txt`。

## 四、先訓練 DQN／DDQN

正式版會在指定 output 產生 frozen checkpoint：

```powershell
$env:PYTHONPATH = "src;."
python -m experiments_v2.run `
  --train `
  --output experiments_v2/results/repro_e1_e5 `
  --seeds 20261128,20261129,20261130,20261131,20261132
```

必要的訓練輸入是 `configs/default.json` 與 `src/edgecloud/rl.py`；訓練 transition
由 simulator 動態建立，不是從 CSV 讀入。輸出 checkpoint 在：

```text
experiments_v2/results/repro_e1_e5/checkpoints/dqn.pt
experiments_v2/results/repro_e1_e5/checkpoints/ddqn.pt
experiments_v2/results/repro_e1_e5/checkpoints/training_history.json
```

若已有可信的 checkpoint，可以跳過 `--train`：

```powershell
$env:PYTHONPATH = "src;."
python -m experiments_v2.run `
  --output experiments_v2/results/repro_e1_e5 `
  --seeds 20261128,20261129,20261130,20261131,20261132 `
  --dqn experiments_v2/results/repro_e1_e5/checkpoints/dqn.pt `
  --ddqn experiments_v2/results/repro_e1_e5/checkpoints/ddqn.pt
```

評估時 checkpoint 會凍結，不會在測試 workload 上更新梯度。重新產生正式結果時，
請保留 `run_manifest.json`、`config_snapshot.json`、checkpoint hash 和 seed。

## 五、快速驗證與完整實驗

先用 smoke test 確認環境：

```powershell
$env:PYTHONPATH = "src;."
python -m experiments_v2.run --smoke `
  --output experiments_v2/results/repro_smoke `
  --dqn experiments_v2/results/repro_e1_e5/checkpoints/dqn.pt `
  --ddqn experiments_v2/results/repro_e1_e5/checkpoints/ddqn.pt
```

完整結果會包含：

- `task_results.csv`：每個 task、情境、strategy 的原始結果。
- `summary.csv`：Mean、P95、Deadline miss、Decision time 等摘要。
- `plots/`：E1--E5 圖表。
- `tables_redesigned/`：報告用表格。
- `statistics/`：跨 evaluation seed 的平均、標準差和 95% CI。
- `training_protocol_中文.md`：DQN／DDQN 訓練與 frozen checkpoint 紀錄。
- `e2_dataset_inventory/`：資料集是否存在的稽核結果。

## 六、E2 真實資料稽核與校準

先檢查資料是否存在，不會自行捏造缺少的圖片或結果：

```powershell
$env:PYTHONPATH = "src;."
python -m experiments_v2.e2_dataset_setup `
  --catalog configs/e2_datasets.json `
  --data-root artifacts/face_data `
  --output experiments_v2/results/e2_dataset_inventory
```

已有本地影像且要重新產生校準：

```powershell
$env:PYTHONPATH = "src;."
python -m experiments_v2.face_benchmark `
  --data-home artifacts/face_data `
  --output configs/face_benchmark.json
```

只在資料夾已具備必要資料時執行 held-out pipeline：

```powershell
$env:PYTHONPATH = "src;."
python -m experiments_v2.face_e2e_validation `
  --data-home artifacts/face_data `
  --benchmark configs/face_benchmark.json `
  --output experiments_v2/results/repro_e1_e5/face_e2e_validation
```

## 七、可重現性邊界

- Simulator／DQN／DDQN 可用固定 seed 重現；CPU、GPU、PyTorch、NumPy 版本仍可能
  造成小幅數值差異。
- E1--E5 的網路、節點容量和故障是研究控制值；不是每次執行都真的切斷實體網路。
- `face_benchmark.json` 的 LFW calibration 和真實手機相機 pipeline 必須分開報告。
- 若要宣稱目標硬體上的實機效能，還要另量測相機 JPEG 大小、三端模型推論、Qdrant
  查詢、RTT、吞吐量、封包遺失和恢復時間。
