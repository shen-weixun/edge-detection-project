"""Reader-friendly Traditional-Chinese tables for the final experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .redesigned_plots import (
    STRATEGY_LABELS,
    e5_recovery_table,
    endpoint_selection_table,
    queue_time_table,
    saturation_table,
    threshold_table,
)


def _read_rows(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _meta(row: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(row.get("metadata", "{}"))
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _number(row: dict[str, Any], field: str, default: float = float("nan")) -> float:
    try:
        return float(row.get(field, default))
    except (TypeError, ValueError):
        return default


def _mean(rows: list[dict[str, Any]], field: str) -> float:
    values = np.asarray([_number(row, field) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float("nan")


def _p95(rows: list[dict[str, Any]], field: str) -> float:
    values = np.asarray([_number(row, field) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.percentile(values, 95)) if len(values) else float("nan")


def _e1_main_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    subset = [row for row in rows if row.get("experiment") == "E1"]
    main: list[dict[str, Any]] = []
    for row in subset:
        try:
            index = int(str(row.get("task_id", "")).rsplit("_", 1)[-1])
        except (TypeError, ValueError):
            index = 999
        if index >= 10:
            main.append(row)
    return main or subset


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> Path:
    values = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(values[0]) if values else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(values)
    return path


def _write_md(path: Path, rows: list[dict[str, Any]], title: str) -> Path:
    fields = list(rows[0]) if rows else []
    lines = [f"# {title}", ""]
    if fields:
        lines += ["| " + " | ".join(fields) + " |", "|" + "|".join("---" for _ in fields) + "|"]
        for row in rows:
            values = []
            for field in fields:
                value = row.get(field, "")
                if isinstance(value, float):
                    value = f"{value:.4f}"
                values.append(str(value))
            lines.append("| " + " | ".join(values) + " |")
    else:
        lines.append("沒有資料。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _e1_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    subset = _e1_main_rows(rows)
    result = []
    for strategy, label in STRATEGY_LABELS.items():
        group = [row for row in subset if row.get("strategy") == strategy]
        if not group:
            continue
        result.append(
            {
                "策略": label,
                "平均完成時間_毫秒": _mean(group, "end_to_end_ms"),
                "P95完成時間_毫秒": _p95(group, "end_to_end_ms"),
                "策略決策時間_毫秒": _mean(group, "decision_time_ms"),
                "Deadline違約率": 1.0 - _mean(group, "deadline_met"),
                "系統成功率": _mean(group, "success"),
            }
        )
    return result


def _e2_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    subset = [row for row in rows if row.get("experiment") == "E2"]
    result = []
    for strategy, label in STRATEGY_LABELS.items():
        group = [row for row in subset if row.get("strategy") == strategy]
        genuine = [row for row in group if _number(row, "is_genuine", 0.0) == 1.0]
        impostor = [row for row in group if _number(row, "is_genuine", 0.0) == 0.0]
        accepted_genuine = sum(_number(row, "authentication_accepted", 0.0) == 1.0 for row in genuine)
        accepted_impostor = sum(_number(row, "authentication_accepted", 0.0) == 1.0 for row in impostor)
        if not group:
            continue
        tar = accepted_genuine / len(genuine) if genuine else float("nan")
        result.append(
            {
                "策略": label,
                "模型": group[0].get("deployment_model", ""),
                "硬體": group[0].get("endpoint_hardware", ""),
                "TAR合法通過率": tar,
                "FRR合法拒絕率": 1.0 - tar,
                "FAR冒用通過率": accepted_impostor / len(impostor) if impostor else float("nan"),
                "系統失敗率": 1.0 - _mean(group, "success"),
                "資料來源": group[0].get("quality_source", ""),
            }
        )
    return result


def _e5_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    subset = [row for row in rows if row.get("experiment") == "E5"]
    result = []
    for scenario in dict.fromkeys(row.get("scenario") for row in subset):
        group = [row for row in subset if row.get("scenario") == scenario]
        meta = _meta(group[0]) if group else {}
        for strategy, label in STRATEGY_LABELS.items():
            policy = [row for row in group if row.get("strategy") == strategy]
            if not policy:
                continue
            result.append(
                {
                    "情境": meta.get("description_zh", scenario),
                    "策略": label,
                    "平均完成時間_毫秒": _mean(policy, "end_to_end_ms"),
                    "系統失敗率": 1.0 - _mean(policy, "success"),
                    "離線快取啟用": bool(meta.get("offline_cache_enabled", False)),
                    "離線註冊待同步比例": _mean(policy, "registry_sync_pending"),
                }
            )
    return result


def _hardware_table() -> list[dict[str, Any]]:
    return [
        {"節點": "Local", "設備": "ESP32-S3-CAM N16R8", "CPU核心": 2, "時脈GHz": 0.24, "記憶體MB": 8, "並行任務": 1, "初始記憶體使用率": "30%", "RTTms": 0, "基線頻寬Mbps": "不適用", "封包遺失率": "不適用", "預算NTD": 350, "模型": "MFN_S8_V1", "精度": "INT8", "模型大小MB": 1.2, "推論框架": "ESP-DL"},
        {"節點": "Edge", "設備": "二手 Orange Pi Zero 2", "CPU核心": 4, "時脈GHz": 1.5, "記憶體MB": 1024, "並行任務": 2, "初始記憶體使用率": "30%", "RTTms": 5, "基線頻寬Mbps": 30, "封包遺失率": "0%", "預算NTD": 550, "模型": "MobileFaceNet", "精度": "FP32", "模型大小MB": 4.7, "推論框架": "NCNN"},
        {"節點": "Cloud", "設備": "二手 HP t630 Thin Client", "CPU核心": 4, "時脈GHz": 2.0, "記憶體MB": 4096, "並行任務": 3, "初始記憶體使用率": "20%", "RTTms": 30, "基線頻寬Mbps": 20, "封包遺失率": "0.1%", "預算NTD": 900, "模型": "GhostNet ×1.3", "精度": "FP32", "模型大小MB": 20.0, "推論框架": "NCNN / ONNX"},
        {"節點": "周邊", "設備": "電源、記憶卡等", "預算NTD": 200},
        {"節點": "總計", "設備": "採購預算上限（未保證現貨成交價）", "預算NTD": 2000},
    ]


def _suitability_table() -> list[dict[str, str]]:
    return [
        {"策略": "Local 固定本地", "適合環境": "離線或網路不可靠，且本地負載低", "主要風險": "ESP32-S3 模型最小，忙碌時速度受限"},
        {"策略": "Edge 固定邊緣", "適合環境": "附近 Orange Pi Zero 2 穩定，RTT 與頻寬可預測", "主要風險": "Edge 壅塞時不會自行改派"},
        {"策略": "Cloud 固定雲端", "適合環境": "需要較大 GhostNet×1.3，且 Cloud 網路穩定", "主要風險": "100 公里路徑的 RTT、封包遺失與 outage 會直接拖慢登入"},
        {"策略": "Rule 門檻規則", "適合環境": "需要最快、最好審查的決策", "主要風險": "門檻需要人工校準，無法理解完整延遲"},
        {"策略": "State 成本估算", "適合環境": "CPU、佇列、頻寬與 RTT 量測可靠", "主要風險": "只看現在，不預測即將發生的變化"},
        {"策略": "DQN", "適合環境": "可反覆訓練、情境可重現的負載", "主要風險": "可能有價值高估，且需要維護 checkpoint"},
        {"策略": "DDQN", "適合環境": "想降低 DQN 選擇價值高估的環境", "主要風險": "仍需要訓練，決策成本高於規則"},
        {"策略": "Smart 預測啟發式", "適合環境": "希望利用歷史趨勢，但仍保留快速決策", "主要風險": "預測器與成本權重需在目標網路重新校準"},
    ]


def write_redesigned_tables(task_csv: str | Path, output_dir: str | Path) -> list[Path]:
    rows = _read_rows(task_csv)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "硬體與模型配置": _hardware_table(),
        "E1_正常登入效能": _e1_table(rows),
        "E2_實測驗證品質": _e2_table(rows),
        "E3_動態網路Cloud選擇": threshold_table(rows),
        "E3_端點選擇比例": endpoint_selection_table(rows),
        "E4_系統飽和點": saturation_table(rows),
        "E4_排隊時間": queue_time_table(rows),
        "E5_異常恢復": _e5_table(rows),
        "E5_可用率與恢復時間": e5_recovery_table(rows),
        "策略適用環境": _suitability_table(),
    }
    written: list[Path] = []
    for name, table in tables.items():
        written.append(_write_csv(output / f"{name}.csv", table))
        written.append(_write_md(output / f"{name}.md", table, name))
    (output / "README_中文.md").write_text(
        "# 最終 E1--E5 實驗表格\n\n"
        "E1 看正常登入速度；E2 看實測人臉驗證品質；E3 看四種網路時間序列與端點選擇；E4 看多人負載飽和與排隊；E5 看異常、Availability 與穩定恢復時間。\n",
        encoding="utf-8",
    )
    return written


def write_redesigned_report(task_csv: str | Path, output_path: str | Path) -> Path:
    rows = _read_rows(task_csv)
    e1 = _e1_table(rows)
    e2 = _e2_table(rows)
    lines = [
        "# EdgeCloud 人臉登入卸載實驗設計與結果摘要",
        "",
        "## 先說清楚本版本的系統",
        "",
        "Local 使用 ESP32-S3-CAM N16R8 與 MFN_S8_V1，Edge 使用二手 Orange Pi Zero 2 與 MobileFaceNet，Cloud 使用二手 HP t630 Thin Client 與 GhostNet×1.3。三個節點模型不同；模擬器中的 buffalo_sc／buffalo_s／buffalo_l 只是目前可取得的實測校準 profile，不把它們冒充成最終部署模型。",
        "",
        "正常網路基線是 Edge 1 公里、30 Mbps、RTT 5 ms、0% 封包遺失；Cloud 100 公里、20 Mbps、RTT 30 ms、0.1% 封包遺失。Local／Edge／Cloud 初始背景 CPU 使用率都是 20%，最大並行是 1／2／3；記憶體使用率是 30%／30%／20%。三端硬體與周邊的採購預算上限合計 NT$2,000。",
        "",
        "## 五個實驗",
        "",
        "1. E1 正常單人登入：100 次逐次登入，前 10 次視為 warm-up，回答正常環境誰最快、P95 多大、策略決策花多久。",
        "2. E2 1:1 驗證品質：合法與冒用樣本各半，TAR、FRR、FAR 取自 LFW／InsightFace 實際校準，不放假設性數字；另列系統失敗率。",
        "3. E3 動態網路：S01 頻寬逐降、S02 突然壅塞、S03 週期性頻寬、S04 RTT 波動；同時統計延遲與 Local／Edge／Cloud 端點選擇比例。",
        "4. E4 負載擴展：從 0.5 到 16 次／秒，含 10% 註冊，觀察 Deadline 違約率與平均／P95 排隊時間。",
        "5. E5 可靠性：複合異常、Cloud 中斷時離線快取登入、註冊暫存與網路恢復同步；以連續 30 秒穩定窗口計算 Recovery time。",
        "",
        "## E1 主要結果表",
        "",
        "| 策略 | 平均完成時間（毫秒） | P95（毫秒） | 決策時間（毫秒） | Deadline 違約率 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in e1:
        lines.append(f"| {row['策略']} | {row['平均完成時間_毫秒']:.2f} | {row['P95完成時間_毫秒']:.2f} | {row['策略決策時間_毫秒']:.2f} | {row['Deadline違約率'] * 100:.2f}% |")
    lines += [
        "",
        "## E2 實測品質摘要",
        "",
        "| 策略 | 模型 | TAR | FRR | FAR | 系統失敗率 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in e2:
        lines.append(f"| {row['策略']} | {row['模型']} | {row['TAR合法通過率'] * 100:.2f}% | {row['FRR合法拒絕率'] * 100:.2f}% | {row['FAR冒用通過率'] * 100:.2f}% | {row['系統失敗率'] * 100:.2f}% |")
    lines += [
        "",
        "## 如何解讀",
        "",
        "E1 的長條圖回答正常環境的基準問題；E2 把模型辨識品質和系統 timeout 分開；E3 同時使用時間序列與端點選擇比例；E4 用熱圖與排隊曲線呈現飽和；E5 用熱圖、Availability 時間序列與 Recovery time 呈現故障韌性。",
        "",
        "E5 Recovery time 定義為：故障結束後，第一個連續 30 秒窗口同時滿足 Availability ≥ 95%，且平均完成時間不超過同一情境故障前基準的 110%。故障窗口採用 NetworkTraceProfile 的模式實際事件區間，而不是共用的報表標籤。",
        "",
        f"本批輸出 {len({row.get('scenario') for row in rows})} 個情境、{len(rows)} 筆策略任務資料。DQN 與 DDQN 應使用本版硬體與網路設定重新訓練後再評估。",
        "",
        "## 不能過度宣稱的地方",
        "",
        "這仍是以實測 LFW／InsightFace 校準資料為基礎的離散事件模擬；正式報告要把 ESP32-S3-CAM、Orange Pi Zero 2、HP t630、實際相機 payload、Qdrant／registry 和網路量測補成實機驗證。0.1% 封包遺失在本模擬採用可重現的期望重傳時間乘數 1/(1-loss)，不是隨機掉包失敗。部署模型名稱與校準 profile 已分開列出，避免把模擬數據誤寫成三端實機結果。",
    ]
    path = Path(output_path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
