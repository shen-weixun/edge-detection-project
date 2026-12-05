# Open-source reference integration

本資料夾保存本研究採用的外部 GitHub 專案 checkout。每個 checkout 都固定在
`run_manifest` 會使用的 commit，避免把「最新版本」當成不可追溯的依賴。
外部程式碼不應被本專案自動改寫；接入工作集中在
`src/edgecloud/opensource.py` 的 adapter。

| 專案 | pinned commit | 授權狀態 | 在本研究的角色 |
|---|---|---|---|
| [futurellm-mec](https://github.com/URL78/futurellm-mec) | `845d2285b03122cb1f8a77f8901ea43c1ed49a48` | MIT（checkout 內含 LICENSE） | 直接重用 `PromptBuilder`、`DecisionDecoder`；以 0=local、1=edge、2=cloud 對接本研究的 Llama API adapter |
| [smart-edgeoffload](https://github.com/arpitap10/smart-edgeoffload) | `ef0ee3798c148af85cbb99f7584f0fc73001f0fd` | checkout 根目錄未見 LICENSE | 本機研究參照；動態呼叫 `DecisionEngine` 與 `CongestionPredictor`，不複製、不修改、不宣稱可再散布 |
| [STEROCEN](https://github.com/gcoUVa/STEROCEN) | `b90d8dc3f147ae2fdca5e177732cec64b89fc895` | GPL-3.0（checkout 內含 LICENSE） | 4-layer Python/Gym、queue reservation、DDQN/heuristics 的外部 simulator 參考；目前不強行改成三節點模型 |
| [EdgeCloudSim](https://github.com/CagataySonmez/EdgeCloudSim) | `83969dd15ad1b09bd6ca1b5d0bc84ae4670cd844` | GPL-3.0（checkout 內含 LICENSE） | Java/CloudSim 網路、移動性、load generator 與 capacity-planning 參考；不是目前 Python runner 的 runtime dependency |
| [PipelineScheduler](https://github.com/tungngreen/PipelineScheduler) | `855c6b45b087ca201d8b043eebe01dce750e5f71` | MIT（checkout 內含 LICENSE） | 後續人臉影像 pipeline、black-box container endpoint、Linux `tc`/真實 5G trace 的實裝參考 |

## 執行方式

正式八策略比較不會自動加入外部參考策略。需要把兩個可執行 adapter 加入同一批
scenario 時，使用：

```powershell
python -m edgecloud.cli run --smoke --opensource
python -m edgecloud.cli sweep --limit 3 --random-samples 0 --opensource
```

新增的策略名稱是 `futurellm_mec` 與 `smart_edgeoffload`。它們是額外的
reference baselines，不會取代正式的 `local/edge/cloud/rule/state/dqn/ddqn/api`。

`futurellm_mec` 可以把 `configs/default.json` 中的 `backend` 改成
`openai_compatible`，再設定 `base_url`、`model` 與對應的 API key environment
variable；這條路徑仍會把外部 API 的實測 decision time 寫入 task-level result。

`smart_edgeoffload` 沒有根目錄授權檔，因此只適合目前工作區的私有研究與方法
比較。若日後要公開 repository、打包發佈或交付實驗環境，必須先取得上游授權，
或移除此 adapter，不能把該 checkout 視為可自由再散布的套件。

## 解讀限制

- 外部專案的 README、論文數字與原始實驗結果不會直接被當成本研究的結果。
- STEROCEN 是 cloud/far-edge/close-edge/end-device 的四層模型；EdgeCloudSim
  是 Java/CloudSim 模型。兩者保留作 cross-simulator sanity check 與設計來源，
  不把不相容的四層或移動性假設偷偷塞進目前三節點模型。
- futurellm-mec 的 external prompt/decode path 與本研究 reward/evaluation 分離，
  因此可以單獨報告 API decision overhead、fallback 與 deadline miss。
