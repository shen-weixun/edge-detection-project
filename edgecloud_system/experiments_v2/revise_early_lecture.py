"""Update the supplied early lecture script with the current verified setup.

The source is preserved outside explicitly identified stale blocks.  The script
also creates an editable Markdown/TXT-style copy and a readable DOCX copy.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(r"C:\Users\thegr\.codex\attachments\cbfe2aad-7afa-44c8-b4d9-81070bce6cbc\貼上的文字.txt")
OUT_DIR = ROOT / "experiments_v2" / "results" / "lecture_early_updated"
OUT_TEXT = OUT_DIR / "EdgeCloud_40分鐘講稿_依目前實驗更新.md"
OUT_DOCX = OUT_DIR / "EdgeCloud_40分鐘講稿_依目前實驗更新.docx"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected one replacement for {label}, got {count}")
    return text.replace(old, new)


def replace_block(text: str, start: str, end: str, new_block: str, label: str) -> str:
    start_at = text.find(start)
    if start_at < 0:
        raise RuntimeError(f"Start marker missing for {label}")
    end_at = text.find(end, start_at + len(start))
    if end_at < 0:
        raise RuntimeError(f"End marker missing for {label}")
    return text[:start_at] + new_block.rstrip() + "\n\n" + text[end_at:]


def update_text() -> str:
    text = SOURCE.read_text(encoding="utf-8")

    old_notes = """- 實驗結果以你最新提供的 15 張圖表、八種策略版本為準。
- Rule、State 的文獻會區分學術方法依據與本專題自行設定的規則。
- Smart EdgeOffload 已找到對應的 GitHub 原始專案。
- 目前尚未取得最新版完整設定檔、模型超參數、硬體測試紀錄及 Kaggle 資料集名稱。因此這些部分會明確標記，避免將自行設定的模擬參數誤稱為公開資料集的實測數值。"""
    new_notes = """- 目前正式模擬 runner 比較八種策略：local、edge、cloud、rule、state、DQN、DDQN、Smart EdgeOffload；最新 E1–E5 執行包含 11 個情境、1,696 筆 task-level 結果及 7 張主要圖表。
- Rule、State 的文獻仍區分學術方法依據與本專題自行校準的工程門檻。
- Smart EdgeOffload 仍以公開 GitHub 專案為參考並由 adapter 接入本模擬器。
- 人臉品質評估已使用真實 InsightFace embedding：LFW 正常基準、OODFace LFW-C-style 退化子集與 CPLFW 官方配對；RMFRD 的完整標註驗證配對尚未取得，因此不把它寫成已完成實測。
- 模擬參數、模型校準數字與資料集實測結果會分開描述，避免把工程設定誤稱為硬體實測。"""
    text = replace_once(text, old_notes, new_notes, "opening notes")

    text = replace_once(text, "當本地設備的 CPU 使用率低於 70%，就優先在本地執行。", "當本地設備 CPU 使用率不超過 65%，且本地 queue 不超過 1，就優先在本地執行。", "rule local")
    text = replace_once(text, "如果本地設備的 CPU 使用率超過 70%，就開始考慮 Edge Server。", "如果 Local 不符合，就檢查 Edge：CPU 不超過 75%、queue 不超過 3、頻寬至少 8 Mbps、RTT 不超過 80 ms。", "rule edge")
    text = replace_once(text, "如果 Edge Server 也非常忙碌，就進一步考慮 Cloud Server。", "如果 Edge 也不符合，再檢查 Cloud：CPU 不超過 85%、queue 不超過 8、頻寬至少 5 Mbps、RTT 不超過 250 ms。", "rule cloud")
    text = replace_once(text, "早期實作中採用的 CPU 門檻參數如下。", "目前正式模擬器採用的 Rule 門檻如下。", "rule intro")
    old_rule_table = """| 判斷項目            | 早期專題設定  |
| --------------- | ------- |
| Local CPU 使用率門檻 | 70%     |
| Edge CPU 使用率門檻  | 80%     |
| Cloud CPU 使用率門檻 | 90%     |
| Edge 頻寬門檻       | 10 Mbps |
| Cloud 頻寬門檻      | 5 Mbps  |
| Edge RTT 門檻     | 100 ms  |
| Cloud RTT 門檻    | 250 ms  |"""
    new_rule_table = """| 判斷項目 | 目前正式設定 |
| --- | --- |
| Local CPU 使用率／queue | 不超過 65%／queue 不超過 1 |
| Edge CPU 使用率／queue | 不超過 75%／queue 不超過 3 |
| Cloud CPU 使用率／queue | 不超過 85%／queue 不超過 8 |
| Edge 頻寬／RTT | 至少 8 Mbps／不超過 80 ms |
| Cloud 頻寬／RTT | 至少 5 Mbps／不超過 250 ms |
| 全部不符合時 fallback | Edge → Local → Cloud |"""
    text = replace_once(text, old_rule_table, new_rule_table, "rule table")
    text = replace_once(text, "例如 CPU 使用率為 69% 的時候，系統可能選擇 Local；當 CPU 使用率上升到 71% 的時候，系統可能突然改用其他節點。", "例如 Local CPU 為 64.9% 且 queue 合格時會通過門檻；升到 65.1% 或 queue 超過 1 時，就會進入下一層判斷。這個跳變是 Rule 的可解釋性與不連續性的同時體現。", "rule threshold example")

    text = replace_once(text, "在我們先前的專題設計中，系統使用 49 維狀態向量。", "目前實作使用 65 維狀態向量；這個維度已由程式驗證，不是示意值。", "state dimension")
    text = replace_once(text, "這 49 個數值包含七個任務特徵，以及 Local、Edge、Cloud 三個節點各自的十四個特徵。", "這 65 個數值包含 5 個任務欄位、三個候選節點各自的模型運算量與品質資訊，以及每個節點 9 個觀測欄位和對應的 missing-value mask。missing mask 很重要，因為未知資料不能被誤當成測量值為零。", "state composition")
    text = replace_once(text, "概念架構圖。隱藏層數量與神經元數量為示意，最新模型的實際規格仍需核對。", "目前 DQN 與 DDQN 使用相同的兩層全連接網路，每層 128 個神經元，輸出 Local、Edge、Cloud 三個 Q-value。", "rl architecture")
    text = replace_once(text, "常見的方法稱為 Epsilon-greedy。", "常見的方法稱為 Epsilon-greedy。\n\n本次設定為 200 個 episode、每個 episode 64 個 task、Replay Buffer 20,000、batch size 64、gamma 0.98、learning rate 0.0005、target network 每 250 步更新一次，DQN 與 DDQN 使用相同的 seed 20261128。測試時載入已完成的 checkpoint 並關閉探索。", "rl training values")
    text = replace_once(text, "假設 Local 一次只能執行一個任務，而 Cloud 可以同時執行四個任務。", "目前設定是 Local 一次 1 個、Edge 2 個、Cloud 3 個平行任務。", "parallel capacity")

    old_node_table = """| 參數         | Local   | Edge    | Cloud    |
| ---------- | ------- | ------- | -------- |
| 基準處理時間     | 200 ms  | 80 ms   | 30 ms    |
| 初始 CPU 使用率 | 50%     | 30%     | 20%      |
| RAM 容量     | 1024 MB | 4096 MB | 16384 MB |
| RTT        | 0 ms    | 10 ms   | 50 ms    |
| 上傳頻寬       | 不適用     | 50 Mbps | 20 Mbps  |
| 平行處理數量     | 1       | 2       | 4        |"""
    new_node_table = """| 參數 | Local | Edge | Cloud |
| --- | --- | --- | --- |
| 設備 | ESP32-S3-CAM N16R8 | 二手 Orange Pi Zero 2 | 二手 HP t630 Thin Client |
| CPU 核心／時脈 | 2／240 MHz | 4／1.5 GHz | 4／2.0 GHz，Turbo 2.2 GHz |
| 記憶體 | 8 MB PSRAM，另有 512 KiB SRAM | 1,024 MB DDR3 | 4,096 MB DDR4 |
| 初始 CPU／記憶體使用率 | 20%／30% | 20%／30% | 20%／20% |
| 最大平行任務 | 1 | 2 | 3 |
| RTT／距離 | 0 ms／0 km | 5 ms／約 1 km | 30 ms／約 100 km |
| 上傳頻寬 | 不適用 | 30 Mbps | 20 Mbps |
| 封包遺失率 | 0% | 0% | 0.1% |
| 目標成本 | NT$350 | NT$550 | NT$900 |"""
    text = replace_once(text, "目前可以追溯到的早期專題基準設定如下：", "目前模擬器採用的低成本異質節點設定如下：", "node table intro")
    text = replace_once(text, old_node_table, new_node_table, "node table")
    text = replace_once(text, "這樣的設計可以讓不同執行位置具有不同的優勢和限制，也讓卸載策略需要在這些條件之間進行取捨。", "三個節點不共用同一個人臉模型：Local 部署 MFN_S8_V1、INT8、約 1.2 MB；Edge 部署 MobileFaceNet、FP32、約 4.7 MB；Cloud 部署 GhostNet ×1.3、FP32、約 20 MB 級。E2 的真實 CPU 校準則分別使用 InsightFace buffalo_sc、buffalo_s、buffalo_l，必須把「部署模型」與「校準模型」分開說明。\n\n這樣的設計可以讓不同執行位置具有不同的模型規模、運算成本與網路限制，也讓卸載策略需要在這些條件之間進行取捨。", "model and node explanation")

    old_experiment_inputs = """目前從實驗圖表可以確認的參數掃描設定如下。

| 實驗變數          | 實際圖表中的測試值                 |
| ------------- | ------------------------- |
| Cloud RTT     | 155、200、250、300、400 ms    |
| Cloud 頻寬      | 2、5、10、20、30 Mbps         |
| Local CPU 使用率 | 5%、25%、45%、65%、85%        |
| Edge CPU 使用率  | 18%、35%、55%、75%、90%       |
| 任務到達率         | 1、4、8、12、16、24、32 tasks/s |
| 任務類型          | 純登入、登入與註冊混合               |
| 動態事件開始        | 約 3000 ms                 |
| 動態事件結束        | 約 5000 ms                 |

例如，在 Cloud RTT 實驗中，我們依序將 RTT 設定為 155、200、250、300 以及 400 毫秒。

在每個測試條件下，觀察不同策略有多少任務被分配到 Cloud。

接下來，在 CPU 實驗中，我們逐步增加 Local 或 Edge 的 CPU 使用率。

觀察策略是否會減少使用負載逐漸升高的節點。

而在二維優勢區域實驗中，我們會將兩個參數組合起來。

例如：

## Cloud 網路環境的參數組合

每一格為一種獨立測試條件

五種 RTT 與五種頻寬，可以組合成 25 種不同的網路測試條件。

透過這種方式，我們就可以進一步觀察 RTT 和頻寬之間是否存在交互影響。

CPU 實驗也是採用相同的概念，將五種 Local CPU 使用率與五種 Edge CPU 使用率組合成二維測試環境。"""
    new_experiment_inputs = """目前正式 runner 的五組實驗如下，E2 的真實模型品質結果另以 face_e2e_validation.json 保存。

| 實驗 | 目前設定 | 主要問題 |
| --- | --- | --- |
| E1 | 正常環境、單人登入、12 個 task | 基礎平均延遲與決策時間 |
| E2 | LFW、OODFace LFW-C-style、CPLFW；RMFRD 待取得 | 真實 1:1 人臉驗證品質與模型成本 |
| E3 | S01 頻寬下降、S02 突然壅塞、S03 週期頻寬、S04 RTT 波動；每條 240 秒 | 動態網路下的反應與恢復 |
| E4 | 0.5 與 8 tasks/s，註冊比例 10% | 負載擴展與飽和 |
| E5 | Edge 忙碌加 Cloud 頻寬下降、Cloud 中斷離線登入、註冊暫存同步 | 可靠性、離線快取與恢復 |

因此目前不再使用舊稿中的 25 格 RTT／頻寬敏感度矩陣與 12 個 CPU／網路組合情境作為正式結果。那些掃描可以保留為探索性實驗，但不能與目前 E2 的真實人臉品質評估混在一起。"""
    text = replace_once(text, old_experiment_inputs, new_experiment_inputs, "experiment input design")

    old_complex = """分別是 Local 忙碌、Edge 忙碌、Cloud 忙碌，以及三個節點同時忙碌。

而網路環境則分成三種情況。

分別是網路正常、Cloud 網路慢且頻寬低，以及 Edge 網路慢且頻寬低。

| CPU 環境   | 網路正常 | Cloud 網路差 | Edge 網路差 |
| -------- | ---- | --------- | -------- |
| Local 忙碌 | S01  | S02       | S03      |
| Edge 忙碌  | S04  | S05       | S06      |
| Cloud 忙碌 | S07  | S08       | S09      |
| 三端忙碌     | S10  | S11       | S12      |

此處 S01 至 S12 為講稿使用的情境示意編號，正式編號應以實驗設定檔為準。

因此，我們可以組合出十二種複雜情境。

例如，當 Local 已經非常忙碌，但是 Cloud 的網路品質也非常差時，策略就必須判斷究竟應該繼續使用 Local、轉往 Edge，還是承擔額外的網路成本使用 Cloud。

這種情境可以幫助我們觀察策略是否具有比較完整的成本取捨能力。

至於忙碌情境的具體 CPU 百分比，以及網路惡化時的 RTT、頻寬等設定，正式報告時應該直接引用每個 Scenario 的設定檔。"""
    new_complex = """目前正式的複雜情境不再使用舊稿的 S01 至 S12 示意矩陣，而是直接以 scenario_index.csv 的情境名稱為準。

E3 的四條網路 trace 分別是：頻寬逐漸下降、突然壅塞、週期性頻寬波動，以及固定頻寬下的 RTT 波動；每條 trace 持續 240 秒，八種策略使用同一個 task stream。

E5 則把應用層可靠性納入：第一個情境是 Edge 忙碌加 Cloud 頻寬下降；第二個是 Cloud 中斷但允許離線登入；第三個是註冊先在 Local／Edge 暫存，網路恢復後再同步 Cloud。事件窗口目前為 70 秒到 150 秒。

這樣的設計與後續人臉登入系統直接對接：登入可以使用本地快取完成，註冊則需要處理同步佇列與重試，而不是只觀察單一節點的 CPU 百分比。"""
    text = replace_once(text, old_complex, new_complex, "complex scenario design")

    old_metrics = """第二個是 P95 Latency。

這個指標代表大約 95% 的任務可以在這個時間之內完成。

透過這個指標，我們可以觀察一般使用者之外，等待時間比較長的那些任務。

第三個是 Deadline Miss Rate。"""
    new_metrics = """第二個是 Latency Standard Deviation，也就是延遲標準差。

這個指標用來表示同一策略的延遲是否穩定。平均值相近時，標準差較小代表使用者等待時間比較一致。

第三個是 Deadline Miss Rate。"""
    text = replace_once(text, old_metrics, new_metrics, "metrics p95 removal")

    old_e1 = """## 5.2 E1 平均完成時間與 P95

首先來看第一個實驗。

在 E1 中，我們主要希望建立所有策略的基礎效能比較。

這裡八種策略都會參與實驗。

我們先來看平均完成時間。

## E1：八策略平均完成時間

實際實驗結果，單位 ms

從這張圖可以看到，目前平均完成時間最低的策略是 DDQN，大約為 473 毫秒。

Cloud-only 的結果也非常接近，大約為 477 毫秒。

而 DQN 大約為 731 毫秒。

至於 Rule、State 和 Smart，三者的平均完成時間都在 1900 毫秒左右。

Local-only 則需要大約 2431 毫秒。

這個結果首先說明，在我們目前設定的環境中，Cloud 具有相當好的處理能力。

即使將所有任務都交給 Cloud，它仍然可以取得接近 DDQN 的平均延遲。

接下來，我們觀察 P95。

DDQN 的 P95 大約是 954 毫秒。

Cloud 大約是 1101 毫秒。

而 Smart、Rule 和 State 則都接近 3553 毫秒。

這代表如果我們使用 Smart，在這個實驗環境中，部分使用者可能需要等待超過三秒才能取得登入結果。

因此，目前在一般環境下，DDQN 和 Cloud 的使用者體驗會比較好。

## 5.3 E1 Deadline 違約率與決策成本

接下來看 Deadline 違約率。

Cloud-only 在這個實驗中，沒有觀察到任務超過指定的 Deadline。

DDQN 的違約率大約為 12.56%。

DQN 大約為 28.56%。

而 Smart、Rule 和 State 的違約率，都是 73.31%。

這個結果代表，這三種策略在目前的環境中，有相當多的任務無法在規定時間內完成。

另一方面，我們也觀察策略本身的決策時間。

## E1：策略決策成本

圖表紀錄值，單位 ms

可以看到，固定式策略的決策成本最低，大約為 0.01 毫秒。

而 Smart 的決策成本大約為 0.04 毫秒，在所有具有動態選擇能力的策略中是最低的。

DQN 和 DDQN 則大約需要 0.25 毫秒。

因此，Smart 在決策效率方面確實具有一定的優勢。

但是，它與 DDQN 之間的決策時間差距只有 0.21 毫秒。

兩者的整體完成時間卻相差超過一秒。

所以，真正影響使用者等待時間的因素，顯然還包含其他的系統成本。

接下來，我們進一步分析這些成本到底來自哪裡。

## 5.4 E1 延遲組成分析

這張圖將一次登入任務所需要的時間，拆分成不同的處理階段。

包含策略決策、資料傳輸、排隊等待、模型運算、推理後處理、資料庫查詢，以及結果回傳。

目前 E1 是正常環境、單人、12 個 task 的基準測試。八種策略的平均端到端延遲如下，單位為毫秒：

| 策略 | 平均延遲 | Deadline 違約率 | 平均決策時間 |
| --- | ---: | ---: | ---: |
| Local | 301.69 | 0% | 0.01 |
| Rule | 301.73 | 0% | 0.05 |
| Smart EdgeOffload | 301.74 | 0% | 0.06 |
| State | 301.78 | 0% | 0.10 |
| Edge | 335.00 | 0% | 0.01 |
| DQN | 335.24 | 0% | 0.25 |
| Cloud | 409.37 | 0% | 0.01 |
| DDQN | 409.61 | 0% | 0.25 |

這一版和早期結果不同，原因是現在 Local、Edge、Cloud 使用不同臉部模型規模，Cloud 還要承擔較大的模型計算成本與約 100 公里的網路距離。因此正常單人情境不是 Cloud 越強就一定越快，Local 反而是目前基準條件下的最低平均延遲。

E1 的重點不是宣稱某個策略永遠最好，而是建立一個乾淨的基準：所有策略都能完成任務，且決策成本相對於模型推論與排隊成本非常小。"""
    new_e1 = """## 5.2 E1 平均完成時間與穩定性

首先來看第一個實驗。

在 E1 中，我們主要希望建立所有策略的基礎效能比較。這裡八種策略都會參與實驗，條件是正常環境、單人登入、12 個 task。

目前八種策略的平均端到端延遲、Deadline 違約率與平均決策時間如下，單位為毫秒：

| 策略 | 平均延遲 | Deadline 違約率 | 平均決策時間 |
| --- | ---: | ---: | ---: |
| Local | 301.69 | 0% | 0.01 |
| Rule | 301.73 | 0% | 0.05 |
| Smart EdgeOffload | 301.74 | 0% | 0.06 |
| State | 301.78 | 0% | 0.10 |
| Edge | 335.00 | 0% | 0.01 |
| DQN | 335.24 | 0% | 0.25 |
| Cloud | 409.37 | 0% | 0.01 |
| DDQN | 409.61 | 0% | 0.25 |

這一版和早期結果不同，原因是現在 Local、Edge、Cloud 使用不同臉部模型規模，Cloud 還要承擔較大的模型計算成本與約 100 公里的網路距離。因此正常單人情境不是 Cloud 越強就一定越快，Local 反而是目前基準條件下的最低平均延遲。

這裡要注意，E1 只有 12 個 task，適合做基準，不適合用來宣稱普遍性的優勢。所有策略在這個情境都沒有 Deadline 違約，代表差異主要來自模型計算與節點／網路設定，而不是失敗率。

## 5.3 E1 決策成本與延遲組成

固定式策略的決策成本約為 0.01 毫秒；Rule 約 0.05 毫秒；Smart 約 0.057 毫秒；State 約 0.10 毫秒；DQN 與 DDQN 約 0.25 毫秒。這些決策時間都遠小於人臉模型推論和排隊可能造成的成本。

因此，E1 的重點不是宣稱某個策略永遠最好，而是建立一個乾淨的基準：策略本身的決策開銷很小，但選錯執行節點或使用不合適的模型規模，仍然會放大端到端延遲。

延遲分解仍然包含策略決策、資料傳輸、排隊等待、模型運算、推理後處理、資料庫查詢與結果回傳。後續分析應以 task_results.csv 的實際分解為準，不再使用早期稿件中未與目前設定同步的 P95、P99 或排隊近似數字。"""
    text = replace_block(text, "## 5.2 E1 平均完成時間與 P95", "# E2　單一因素敏感度與策略優勢區域", new_e1, "E1 results")

    new_e2_to_e5 = """# E2　人臉辨識品質與模型成本評測

## 5.5 E2 資料集與 1:1 驗證流程

目前 E2 不再把 RTT、頻寬敏感度和人臉辨識品質混在同一組實驗。E2 的目的，是先確認三個端點模型在正常、退化和跨姿態影像下的辨識品質與推論成本。

登入流程採 1:1 verification 來評估模型：一張影像先產生 embedding，再與同一身份或不同身份的另一張影像計算 cosine similarity。threshold 先在 LFW calibration split 固定，再套用到測試配對，避免每個資料集各自調門檻造成不公平。

目前使用的資料是 LFW 正常環境基準、OODFace LFW-C-style 退化子集，以及使用官方配對 CSV 的 CPLFW 跨姿態資料。RMFRD 的 raw sample repository 已保存作為參考，但完整的真實口罩驗證配對尚未取得，因此 E2 報告不填入 RMFRD 假設數據。

## 5.6 E2 實際辨識結果

LFW 中，Local／Edge／Cloud 對應的 InsightFace buffalo_sc、buffalo_s、buffalo_l 都得到 TAR 100%、FAR 0%。這只能說明目前選定的乾淨 LFW 子集與固定 threshold 可以正常運作，不能直接等同於正式產品的安全保證。

在 OODFace LFW-C-style 退化子集中，Local／Edge 的 TAR 約 96.98%，Cloud 大模型約 99.72%；Cloud 的拒絕錯誤略低，但平均推論時間約 424.85 毫秒，Local 約 27.96 毫秒。影像嚴重退化時，三個模型的 embedding 成功率約 80%，所以這裡必須把「模型拒絕」與「根本沒有成功產生 embedding」分開解釋。

CPLFW 使用 600 組官方配對，實際有效評估為 Local 578 組、Edge 578 組、Cloud 587 組。Local／Edge 的 Accuracy 約 92.91%、TAR 約 92.57%、FAR 約 6.74%；Cloud 大模型 Accuracy 約 95.91%、TAR 約 97.32%、FAR 約 5.56%。這顯示大模型對跨姿態較有優勢，但平均 CPU 推論時間約 548.47 毫秒，明顯高於 Local 的 29.72 毫秒。

因此 E2 的結論是速度與辨識品質存在取捨：Local 適合低延遲和離線登入，Cloud 適合較高品質但必須承擔模型與網路成本，Edge 則是兩者之間的折衷。這些數字來自實際 InsightFace CPU 推論，不是早期的假設性 Accuracy。

## 5.7 E2 與卸載策略的關係

E2 本身不是用來宣稱某個卸載策略一定能提高 Accuracy。卸載策略決定任務去哪裡，端點模型決定在該處能否成功產生 embedding 以及辨識品質。若三個端點使用不同模型，策略比較就必須同時記錄 chosen node、model profile、embedding success、TAR、FAR、FNMR 以及端到端延遲。

這也是後續人臉登入應用需要保存的最小證據鏈：影像是否成功偵測、embedding 是否成功、相似度是多少、是否通過 threshold、是否在 deadline 內完成，以及註冊資料是否已同步到 Cloud registry。

# E3　動態網路環境與策略適應

## 5.8 E3 四條網路 trace

E3 不再使用舊稿中無法由目前正式 runner 重現的單一 RTT 斜率或 24 tasks/s 負載敘述，而是使用四條有時間順序的網路 trace：S01 頻寬逐漸下降、S02 網路突然壅塞、S03 週期性頻寬波動、S04 固定頻寬下的 RTT 波動。每條 trace 持續 240 秒，所有策略看到相同的 task stream。

四條 trace 合併後，目前結果如下：

| 策略 | 平均延遲 | Deadline 違約率 |
| --- | ---: | ---: |
| Local | 334.23 ms | 0% |
| Rule | 334.27 ms | 0% |
| Smart EdgeOffload | 334.27 ms | 0% |
| State | 334.32 ms | 0% |
| Edge | 426.96 ms | 16.25% |
| DQN | 453.58 ms | 20% |
| DDQN | 504.61 ms | 20% |
| Cloud | 532.35 ms | 22.5% |

這裡不能說 Local、Rule、State 和 Smart 在所有動態網路環境都一樣好；目前數字是四條 trace 的合併平均。真正的分析應該回到四張時間圖，觀察網路惡化發生的時間、策略選擇是否改變，以及恢復後多久回到原本的行為。

## 5.9 E3 研究重點

S01 和 S02 用來看策略是否能在遠端傳輸成本突然變差時減少 Cloud／Edge；S03 用來看有沒有歷史趨勢的策略可以避免週期性波動造成反覆切換；S04 則用來區分「頻寬足夠」和「RTT 過高」這兩種不同網路問題。

因此 E3 的重點不是單純畫很多折線，而是看每條 trace 的事件前、事件中和恢復後三個區段。對 Smart 而言，Holt-Winters 類預測可能在週期性變化中有幫助，但對突然壅塞不應直接宣稱已經成功預測；對 DQN／DDQN 而言，目前 observation 沒有額外 history encoder，也不能把它們描述成顯式預測模型。

# E4　負載擴展與系統飽和

## 5.10 E4 登入與註冊混合負載

E4 目前使用同時請求率 0.5 與 8 tasks/s，註冊比例固定為 10%，用來觀察 Local、Edge、Cloud 三個不同模型端點在佇列競爭下的表現。這是應用導向的負載擴展測試，不再沿用舊稿中 1、4、8、12、16、24、32 tasks/s 的未同步掃描表。

目前兩個負載點合併的結果如下：

| 策略 | 平均延遲 | Deadline 違約率 |
| --- | ---: | ---: |
| State | 614.01 ms | 0% |
| Rule | 616.63 ms | 5% |
| DQN | 646.58 ms | 5% |
| DDQN | 687.54 ms | 2.5% |
| Smart EdgeOffload | 725.09 ms | 10% |
| Cloud | 1039.53 ms | 37.5% |
| Edge | 1203.30 ms | 40% |
| Local | 2531.73 ms | 45% |

這組結果支持目前的工程判斷：State 的即時成本估算在這個負載設定下最穩定；Rule 的表現很接近，但有門檻跳變；DDQN 的平均延遲不是最低，卻有較低的違約率；Local 在註冊和登入混合後容易形成長 queue。

但目前 E4 只有兩個正式負載點，因此報告時應說「在目前測試點的比較」，不能宣稱已完整找到系統飽和曲線。後續要增加更多 arrival rate、更多並行使用者和不同 registration fraction，才能估計真正的 saturation threshold。

# E5　可靠性、離線登入與註冊同步

## 5.11 E5 三種應用層突發情境

E5 將研究從「誰比較快」延伸到「服務出問題時是否仍然可用」。目前包含三個情境：Edge 忙碌加 Cloud 頻寬下降、Cloud 中斷但允許離線登入，以及註冊先在 Local／Edge 暫存、網路恢復後再同步 Cloud registry。事件窗口為 70 秒到 150 秒。

三個情境合併後的結果如下：

| 策略 | 平均延遲 | Deadline 違約率 |
| --- | ---: | ---: |
| Rule | 395.70 ms | 0% |
| State | 395.75 ms | 0% |
| Smart EdgeOffload | 406.14 ms | 0% |
| DQN | 420.78 ms | 0% |
| Edge | 423.87 ms | 0% |
| Local | 425.92 ms | 10% |
| DDQN | 513.59 ms | 3.33% |
| Cloud | 545.13 ms | 10% |

這裡的重點不是把平均延遲當成唯一答案。Cloud 中斷情境下，離線登入能否使用已同步的 Local／Edge template cache，才是使用者是否能登入的關鍵；註冊情境則要另外記錄暫存佇列、重試次數、同步成功時間與 registry consistency。

## 5.12 E5 對後續系統的意義

目前 E5 已經把應用需要的兩個機制放入模擬：離線登入快取，以及註冊暫存後同步。下一步實裝時，應把「登入可用」和「註冊已同步」分成兩個狀態，不可以因為 Local 暫存成功就直接宣稱 Cloud registry 已完成更新。

因此，E5 的研究結論是：在網路不可靠時，State／Rule 目前具有較穩定的模擬表現；Local cache 提供離線可用性；Cloud 仍然是最終 registry，但不能被假設成永遠可達。"""
    text = replace_block(text, "# E2　單一因素敏感度與策略優勢區域", "# 第六章　研究結論與未來方向", new_e2_to_e5, "E2-E5 results")

    old_conclusion = """## 6.1 研究結論

最後整理我們這次專題的研究結果。

透過統一的 Local、Edge 和 Cloud 運算卸載評測環境，我們比較了八種不同的決策策略。

從實驗中，我們主要得到以下幾項研究發現。

第一，複雜的決策演算法不一定能在所有環境下取得比較好的效能。

例如 Cloud-only 雖然只是一種固定式策略，但是在目前的正常環境及部分高負載環境中，仍然具有相當好的表現。

因此，固定式策略具有重要的比較價值。

第二，在我們目前的系統中，排隊等待時間是影響整體完成時間的主要因素。

即使某個策略只需要極短的時間就可以完成決策，如果它將大量任務分配到已經壅塞的節點，最後仍然可能造成很高的端到端延遲。

第三，DQN 和 DDQN 的比較結果顯示，在目前的多數基礎環境、CPU 敏感度及網路參數掃描中，DDQN 具有比較廣泛的效能優勢。

不過在部分高負載及極端環境下，其他策略仍然可能取得更好的結果。

第四，Smart EdgeOffload 具有較低的決策時間成本，並且在部分低負載環境及高度資源壅塞的複雜情境下，展現出局部的效能優勢。

但是從整體結果來看，Smart 在一般環境下仍然存在明顯的排隊問題，而且對於 Cloud 網路參數的變化，其決策行為也相對穩定。

這代表預測式決策方法的效能，仍然受到成本模型、預測準確度，以及任務分配機制的影響。"""
    new_conclusion = """## 6.1 研究結論

最後整理我們這次專題的研究結果。

透過統一的 Local、Edge 和 Cloud 運算卸載評測環境，我們比較了八種不同的決策策略，並把三個不同規模的人臉模型接到同一個 workload。

從目前已驗證的實驗中，我們主要得到以下幾項研究發現。

第一，複雜的決策演算法不一定在所有環境下都較好。E1 正常單人測試中，Local 平均約 301.69 ms，Cloud 約 409.37 ms；原因是目前 Cloud 使用較大模型並承擔約 100 公里網路成本。因此固定式策略仍然是不可省略的基準。

第二，決策時間通常只有 0.01 到 0.25 ms 等級，真正影響端到端等待時間的往往是模型推論、傳輸與 queue。策略不能只追求決策本身很快，還要避免把任務集中到已經塞車的節點。

第三，E2 的真實 InsightFace 評估顯示，大模型在 CPLFW 跨姿態上 TAR 較高，但推論時間也明顯增加；因此模型品質與卸載延遲必須分開量測，不能用單一 Accuracy 代表整個登入系統。

第四，E3–E5 顯示 State、Rule 和 Smart 在目前部分動態與可靠性情境中表現接近，但它們的理由不同：State 直接估算目前成本，Rule 依賴門檻，Smart 使用歷史趨勢。這一版沒有證據支持 Smart 全面勝出，也沒有證據支持 DDQN 在每種環境都最好。

第五，RMFRD 完整驗證配對尚未取得，Cloud registry 的離線同步仍需實機測試。因此目前結論是可重現的研究基線，不是正式產品安全性或部署效能保證。"""
    text = replace_once(text, old_conclusion, new_conclusion, "conclusion")

    text = replace_once(text, "| 資料集           | Kaggle 或其他公開資料集的名稱與連結              | 高    |", "| 資料集           | LFW、OODFace LFW-C-style、CPLFW；RMFRD 待取得 | 高    |", "appendix datasets")
    text = replace_once(text, "| DQN/DDQN      | 隱藏層、Learning Rate、Gamma、Batch Size | 高    |", "| DQN/DDQN      | 已固定 2×128、Learning Rate 0.0005、Gamma 0.98、Batch Size 64 | 高    |", "appendix rl")
    text = replace_once(text, "| E4 情境設定       | 十二種情境各自的 CPU、RTT、頻寬                | 高    |", "| E4 情境設定       | 0.5／8 tasks/s、註冊比例 10%                 | 高    |", "appendix e4")
    text = replace_once(text, "| E5 動態事件       | 事件發生前後的具體參數數值                      | 高    |", "| E5 動態事件       | 三種可靠性情境、70–150 秒事件窗口             | 高    |", "appendix e5")
    text = replace_once(text, "延遲分解仍然包含策略決策、資料傳輸、排隊等待、模型運算、推理後處理、資料庫查詢與結果回傳。後續分析應以 task_results.csv 的實際分解為準，不再使用早期稿件中未與目前設定同步的 P95、P99 或排隊近似數字。", "延遲分解仍然包含策略決策、資料傳輸、排隊等待、模型運算、推理後處理、資料庫查詢與結果回傳。後續分析應以 task_results.csv 的實際分解為準。", "remove stale percentile wording")
    text = replace_once(text, "| 29 | E2 Sensitivity Analysis                 |", "| 29 | E2 Face Verification Quality            |", "slide e2a")
    text = replace_once(text, "| 30 | E2 Performance Regions                  |", "| 30 | E2 Model Cost and Availability          |", "slide e2b")
    text = replace_once(text, "| 31 | E3 Workload Scalability                 |", "| 31 | E3 Dynamic Network Traces               |", "slide e3a")
    text = replace_once(text, "| 32 | E3 SLA Violation Threshold              |", "| 32 | E3 Event Response and Recovery          |", "slide e3b")
    text = replace_once(text, "| 33 | E4 Multi-factor Conflict                |", "| 33 | E4 Load Scalability                     |", "slide e4a")
    text = replace_once(text, "| 34 | E4 Core Strategy Comparison             |", "| 34 | E4 Saturation and Deadline              |", "slide e4b")
    text = replace_once(text, "| 35 | E5 Dynamic Environment                  |", "| 35 | E5 Reliability and Offline Login        |", "slide e5a")
    text = replace_once(text, "| 36 | E5 Strategy Response                    |", "| 36 | E5 Registration Sync Recovery           |", "slide e5b")
    text = replace_once(text, "本次講稿的圖表結果解讀信心程度為高；Smart 原始專案與 DQN、DDQN 文獻的介紹為高；最新版專題參數、Rule 與 State 的具體程式實作、資料集來源及訓練超參數仍需核對。", "本次講稿中，E1–E5 模擬輸出與 E2 的 LFW／OODFace LFW-C-style／CPLFW 實測結果已由目前專案檔案驗證；Smart、DQN、DDQN 的方法說明與目前程式接線已核對。RMFRD 完整驗證配對、實體設備端到端量測、Qdrant／FAISS registry 壓力測試與多 training seeds 仍未完成。", "final confidence note")

    return text


def set_font(run, size=10.5, bold=False, italic=False):
    run.font.name = "Microsoft JhengHei"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Microsoft JhengHei")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def set_cell(cell, text: str, header: bool = False):
    cell.text = text
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for paragraph in cell.paragraphs:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if header else WD_ALIGN_PARAGRAPH.LEFT
        for run in paragraph.runs:
            set_font(run, size=9.2 if header else 9.0, bold=header)
            if header:
                run.font.color.rgb = RGBColor(255, 255, 255)
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "1F4E79" if header else "FFFFFF")
    tc_pr.append(shd)


def add_table(doc: Document, lines: list[str]):
    rows = []
    for line in lines:
        if not line.strip().startswith("|"):
            continue
        cells = [part.strip() for part in line.strip().strip("|").split("|")]
        if cells and all(set(cell) <= set("-: ") for cell in cells):
            continue
        rows.append(cells)
    if not rows:
        return
    table = doc.add_table(rows=len(rows), cols=max(len(row) for row in rows))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for r_index, row in enumerate(rows):
        for c_index in range(len(table.rows[r_index].cells)):
            value = row[c_index] if c_index < len(row) else ""
            set_cell(table.rows[r_index].cells[c_index], value, header=r_index == 0)
    doc.add_paragraph()


def build_docx(text: str) -> None:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.72)
    section.right_margin = Inches(0.72)
    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft JhengHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft JhengHei")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.12
    for style_name, size in (("Title", 22), ("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)):
        style = doc.styles[style_name]
        style.font.name = "Microsoft JhengHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft JhengHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)

    lines = text.splitlines()
    index = 0
    in_code = False
    code_lines: list[str] = []
    while index < len(lines):
        line = lines[index]
        if line.strip().startswith("```"):
            if in_code:
                paragraph = doc.add_paragraph()
                paragraph.paragraph_format.left_indent = Inches(0.18)
                run = paragraph.add_run("\n".join(code_lines))
                set_font(run, size=7.5)
                code_lines = []
            in_code = not in_code
            index += 1
            continue
        if in_code:
            code_lines.append(line)
            index += 1
            continue
        if line.strip() == "---":
            index += 1
            continue
        if line.startswith("# "):
            paragraph = doc.add_paragraph(style="Title")
            paragraph.add_run(line[2:].strip())
            for run in paragraph.runs:
                set_font(run, size=22, bold=True)
            index += 1
            continue
        if line.startswith("## "):
            paragraph = doc.add_paragraph(style="Heading 1")
            paragraph.add_run(line[3:].strip())
            index += 1
            continue
        if line.startswith("### "):
            paragraph = doc.add_paragraph(style="Heading 2")
            paragraph.add_run(line[4:].strip())
            index += 1
            continue
        if line.strip().startswith("|"):
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            add_table(doc, table_lines)
            continue
        if not line.strip():
            index += 1
            continue
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(5)
        if line.startswith(">"):
            paragraph.paragraph_format.left_indent = Inches(0.2)
        clean = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        clean = clean.replace("`", "")
        run = paragraph.add_run(clean)
        set_font(run, size=9.7 if line.startswith("-") or line.startswith("*") else 10.5)
        index += 1
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    updated = update_text()
    OUT_TEXT.write_text(updated, encoding="utf-8")
    build_docx(updated)
    print(f"TEXT={OUT_TEXT}")
    print(f"DOCX={OUT_DOCX}")


if __name__ == "__main__":
    main()
