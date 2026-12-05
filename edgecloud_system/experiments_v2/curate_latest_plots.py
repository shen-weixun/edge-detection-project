"""Collect the latest report-ready plots without deleting historical outputs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments_v2" / "results" / "plots_latest_ready"
FORMAL = ROOT / "experiments_v2" / "results" / "e1_e5_heterogeneous"
FACE = ROOT / "experiments_v2" / "results" / "e2_face_quality_final"
FACE_PIXELATE = ROOT / "experiments_v2" / "results" / "e2_face_quality_pixelate_v3"


def copy_plot(source: Path, target_name: str, purpose: str, source_run: str) -> dict[str, str]:
    if not source.exists():
        raise FileNotFoundError(source)
    target = OUT / target_name
    # Some Windows viewers keep an already-copied Chinese-named PNG open.
    # Avoid rewriting an identical file; changed plots are still replaced.
    if target.exists() and source.read_bytes() != target.read_bytes():
        target.unlink()
    if not target.exists():
        shutil.copy2(source, target)
    return {
        "file": target_name,
        "purpose": purpose,
        "source_run": source_run,
        "source_file": str(source.relative_to(ROOT)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    entries = [
        copy_plot(
            FORMAL / "plots" / "01_E1_正常登入效能.png",
            "01_E1_正常登入效能.png",
            "比較正常單人登入下八種策略的平均效能與 Deadline 違約率。",
            "e1_e5_heterogeneous",
        ),
        copy_plot(
            FORMAL / "plots" / "02_E1_延遲組成.png",
            "02_E1_延遲組成.png",
            "拆解決策、傳輸、排隊與模型運算所造成的延遲。",
            "e1_e5_heterogeneous",
        ),
        copy_plot(
            FACE / "plots" / "E2_模型成本與影像可用率.png",
            "03_E2_模型成本與影像可用率.png",
            "使用 LFW、OODFace LFW-C、CPLFW 的真實 InsightFace 平均推論時間與 embedding 成功率。",
            "e2_face_quality_final",
        ),
        copy_plot(
            FACE_PIXELATE / "plots" / "E2_OODFace各情境拒絕率.png",
            "04_E2_OODFace各情境拒絕率.png",
            "比較光線、雜訊、壓縮、模糊、像素化與遮擋下的 FRR；新版 pixelate_s2～s5 已補上有效配對。",
            "e2_face_quality_pixelate_v3",
        ),
        copy_plot(
            FORMAL / "plots" / "04_E3_S01至S04_動態網路八策略.png",
            "05_E3_S01至S04_動態網路八策略.png",
            "觀察頻寬下降、突然壅塞、週期頻寬與 RTT 波動時八種策略的反應。",
            "e1_e5_heterogeneous",
        ),
        copy_plot(
            FORMAL / "plots" / "08_E3_端點選擇分布.png",
            "E3_端點選擇分布.png",
            "以 100% stacked bar 呈現各策略在 S01–S04 的 Local／Edge／Cloud 選擇比例。",
            "e1_e5_heterogeneous",
        ),
        copy_plot(
            FORMAL / "plots" / "05_E4_負載擴展與飽和熱圖.png",
            "06_E4_負載擴展與飽和熱圖.png",
            "比較請求率增加時各策略的平均延遲與系統飽和趨勢。",
            "e1_e5_heterogeneous",
        ),
        copy_plot(
            FORMAL / "plots" / "09_E4_排隊時間與負載.png",
            "E4_排隊時間與負載.png",
            "呈現各策略的平均與 P95 Queue time 如何隨請求率增加。",
            "e1_e5_heterogeneous",
        ),
        copy_plot(
            FORMAL / "plots" / "06_E5_複合異常與恢復熱圖.png",
            "07_E5_複合異常與恢復熱圖.png",
            "比較 Edge 忙碌、Cloud 頻寬下降、Cloud 中斷與註冊同步恢復情境。",
            "e1_e5_heterogeneous",
        ),
        copy_plot(
            FORMAL / "plots" / "10_E5_Availability時間序列.png",
            "E5_Availability時間序列.png",
            "呈現故障期間與恢復後各策略的 Availability 時間序列。",
            "e1_e5_heterogeneous",
        ),
        copy_plot(
            FORMAL / "plots" / "11_E5_Recovery時間.png",
            "E5_Recovery時間.png",
            "以連續 30 秒穩定窗口計算各策略的 Recovery time。",
            "e1_e5_heterogeneous",
        ),
        copy_plot(
            FORMAL / "plots" / "07_決策成本與登入效能取捨.png",
            "08_決策成本與登入效能取捨.png",
            "呈現策略自身決策時間與端到端登入延遲的取捨。",
            "e1_e5_heterogeneous",
        ),
    ]

    # Generate a Chinese training plot from the newest formal checkpoint history.
    history = FORMAL / "checkpoints" / "training_history.json"
    if history.exists():
        import matplotlib
        import numpy as np

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Arial Unicode MS", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        payload = json.loads(history.read_text(encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = {"dqn": "#1976D2", "ddqn": "#7B1FA2"}
        labels = {"dqn": "DQN", "ddqn": "DDQN"}
        for name in ("dqn", "ddqn"):
            values = np.asarray(payload.get(name, []), dtype=float)
            if not len(values):
                continue
            x_raw = np.arange(1, len(values) + 1)
            ax.plot(x_raw, values, alpha=0.18, color=colors[name])
            window = max(1, min(15, len(values) // 10))
            smooth = np.convolve(values, np.ones(window) / window, mode="valid")
            x_smooth = np.arange(window, len(values) + 1)
            ax.plot(x_smooth, smooth, linewidth=2.2, color=colors[name], label=f"{labels[name]} 滾動平均")
        ax.set_title("DQN 與 DDQN 訓練獎勵變化（越接近 0 越好）")
        ax.set_xlabel("訓練回合")
        ax.set_ylabel("每回合平均獎勵")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        target = OUT / "09_DQN_DDQN_訓練獎勵.png"
        fig.savefig(target, dpi=160, bbox_inches="tight")
        plt.close(fig)
        entries.append(
            {
                "file": target.name,
                "purpose": "確認 DQN 與 DDQN 在 200 個 episode 的平均 reward 變化；reward 越接近 0 越好。",
                "source_run": "e1_e5_heterogeneous/checkpoints",
                "source_file": str(history.relative_to(ROOT)),
            }
        )

    manifest = {
        "title": "最新可直接使用的報告圖表",
        "count": len(entries),
        "main_simulation_run": "e1_e5_heterogeneous",
        "face_quality_run": "e2_face_quality_final + e2_face_quality_pixelate_v3",
        "note": "只整理複製圖表，不刪除任何歷史結果。E1/E3/E4/E5 使用完整正式批次；E2 使用真實 InsightFace 品質驗證圖。pixelate 使用 INTER_LINEAR 重建以保留中高嚴重度的可評估配對。",
        "figures": entries,
    }
    (OUT / "plot_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = """# 最新可直接使用的圖表

這個資料夾只保留目前最適合放入報告或簡報的圖表，原始結果資料夾沒有被刪除。

## 建議使用順序

1. `01_E1_正常登入效能.png`：先回答正常環境誰比較快。
2. `02_E1_延遲組成.png`：解釋延遲是由哪一部分造成。
3. `03_E2_模型成本與影像可用率.png`：說明模型規模與實際人臉推論成本。
4. `04_E2_OODFace各情境拒絕率.png`：說明影像退化時的驗證品質。
5. `05_E3_S01至S04_動態網路八策略.png`：說明網路變動下的策略反應。
6. `E3_端點選擇分布.png`：說明各策略實際選擇 Local／Edge／Cloud 的比例。
7. `06_E4_負載擴展與飽和熱圖.png`：說明請求量增加後的系統承載能力。
8. `E4_排隊時間與負載.png`：說明排隊時間如何隨負載增加。
9. `07_E5_複合異常與恢復熱圖.png`：說明故障、離線登入與恢復同步。
10. `E5_Availability時間序列.png`：說明故障期間與恢復後的可用率。
11. `E5_Recovery時間.png`：比較各策略恢復至穩定狀態所需時間。
12. `08_決策成本與登入效能取捨.png`：回答複雜策略是否值得額外決策成本。
13. `09_DQN_DDQN_訓練獎勵.png`：補充說明 DQN／DDQN 是否有學習趨勢。

## 資料來源

- E1、E3、E4、E5：`e1_e5_heterogeneous` 完整正式批次。
- E2：模型成本圖使用 `e2_face_quality_final`；OODFace FRR 圖使用 `e2_face_quality_pixelate_v3`，其中 pixelate_s2～s5 已重新生成並補上有效配對。
- DQN／DDQN 訓練曲線：`e1_e5_heterogeneous/checkpoints/training_history.json`。

## 報告注意事項

E2 圖表是模型品質與推論成本評估，不代表卸載策略本身可以直接提高辨識準確率。RMFRD 完整資料、實體設備端到端測試與多組 training seed 仍屬後續工作。
"""
    (OUT / "README_圖表使用說明.md").write_text(readme, encoding="utf-8")
    print(f"CURATED={OUT}")
    print(f"PLOTS={len(entries)}")


if __name__ == "__main__":
    main()
