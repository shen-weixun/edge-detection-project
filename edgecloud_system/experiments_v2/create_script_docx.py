"""Create the E1-E5, real-face-1:N, eight-strategy 30-minute Word script."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments_v2" / "results" / "e1_e5_face_1n_real"
PLOTS = RESULTS / "plots"
OUTPUT = RESULTS / "EdgeCloud_E1-E5_真實InsightFace_1N_八策略_30分鐘簡報講稿.docx"

BLACK = RGBColor(0, 0, 0)
BLUE = "1F4E79"
LIGHT_GRAY = "F2F2F2"
BORDER = "D9D9D9"
STRATEGIES = ("local", "edge", "cloud", "rule", "state", "dqn", "ddqn", "smart_edgeoffload")
LABELS = {
    "local": "Local",
    "edge": "Edge",
    "cloud": "Cloud",
    "rule": "Rule",
    "state": "State",
    "dqn": "DQN",
    "ddqn": "DDQN",
    "smart_edgeoffload": "Smart EdgeOffload",
}


def set_run_font(run, name="Microsoft JhengHei", size=None, bold=None, italic=None, color=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rpr.rFonts.set(qn("w:ascii"), name)
    rpr.rFonts.set(qn("w:hAnsi"), name)
    rpr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_border(cell, color=BORDER, size="4"):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = borders.find(qn("w:" + edge))
        if node is None:
            node = OxmlElement("w:" + edge)
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), size)
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), color)


def set_cell_margins(cell, top=80, start=90, bottom=80, end=90):
    tc_pr = cell._tc.get_or_add_tcPr()
    margins = tc_pr.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        tc_pr.append(margins)
    for name, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = margins.find(qn("w:" + name))
        if node is None:
            node = OxmlElement("w:" + name)
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def remove_paragraph_borders(target):
    p_pr = target._element.get_or_add_pPr() if hasattr(target, "_element") else target._p.get_or_add_pPr()
    border = p_pr.find(qn("w:pBdr"))
    if border is not None:
        p_pr.remove(border)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend((begin, instruction, end))
    set_run_font(run, size=9, color=RGBColor(100, 100, 100))


def add_body(doc, text, *, italic=False):
    paragraph = doc.add_paragraph(style="Normal")
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.16
    run = paragraph.add_run(text)
    set_run_font(run, size=11, italic=italic)
    return paragraph


def add_note(doc, text):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.15)
    paragraph.paragraph_format.space_after = Pt(5)
    run = paragraph.add_run(text)
    set_run_font(run, size=9.5, italic=True, color=RGBColor(90, 90, 90))
    return paragraph


def add_figure(doc, image_path, caption, width=6.55):
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(5)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run()
    inline = run.add_picture(str(image_path), width=Inches(width))
    inline._inline.docPr.set("descr", caption)
    caption_paragraph = doc.add_paragraph()
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_paragraph.paragraph_format.space_after = Pt(8)
    caption_paragraph.paragraph_format.keep_together = True
    caption_run = caption_paragraph.add_run(caption)
    set_run_font(caption_run, size=9, italic=True, color=RGBColor(90, 90, 90))


def add_section(doc, title, timing, paragraphs, figure=None):
    heading = doc.add_heading(title, level=1)
    heading.paragraph_format.space_before = Pt(11)
    heading.paragraph_format.space_after = Pt(3)
    timing_paragraph = doc.add_paragraph()
    timing_run = timing_paragraph.add_run(timing)
    set_run_font(timing_run, size=10, bold=True, color=RGBColor(31, 78, 121))
    for paragraph in paragraphs:
        add_body(doc, paragraph)
    if figure:
        add_figure(doc, figure[0], figure[1])


def read_csv(name):
    with (RESULTS / "tables" / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(row, key):
    return float(row[key])


def load_metrics():
    overall = {row["strategy"]: row for row in read_csv("strategy_overall.csv")}
    by_experiment = {(row["experiment"], row["strategy"]): row for row in read_csv("summary_by_experiment_strategy.csv")}
    return overall, by_experiment


def load_face_benchmark():
    with (ROOT / "configs" / "face_benchmark.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ms(value):
    return f"{value:,.1f}"


def pct(value):
    return f"{value * 100:.2f}%"


def add_schedule_table(doc):
    doc.add_heading("報告流程與時間", level=1)
    rows = [("研究介紹", "0:00–4:00"), ("實驗設計與策略範圍", "4:00–12:00"), ("整體結果", "12:00–16:00"), ("E1–E5 結果", "16:00–29:00"), ("結論", "29:00–30:00")]
    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, value in zip(table.rows[0].cells, ("段落", "時間")):
        cell.text = value
        shade_cell(cell, BLUE)
        set_cell_border(cell)
        set_cell_margins(cell)
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                set_run_font(run, size=10, bold=True, color=RGBColor(255, 255, 255))
    set_repeat_table_header(table.rows[0])
    for index, values in enumerate(rows):
        cells = table.add_row().cells
        for column, (cell, value) in enumerate(zip(cells, values)):
            cell.text = value
            shade_cell(cell, LIGHT_GRAY if index % 2 else "FFFFFF")
            set_cell_border(cell)
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if column == 0 else WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    set_run_font(run, size=10)


def add_summary_table(doc, overall):
    doc.add_heading("整體結果數字", level=1)
    add_body(doc, "這張表只做整體尺度比較。平均延遲和 P95 越低越好，deadline 違約率越接近零越好。")
    table = doc.add_table(rows=1, cols=7)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ("策略", "平均 ms", "P95 ms", "P99 ms", "Deadline 違約", "完成率", "決策 ms")
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = value
        shade_cell(cell, BLUE)
        set_cell_border(cell)
        set_cell_margins(cell)
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                set_run_font(run, size=8.7, bold=True, color=RGBColor(255, 255, 255))
    set_repeat_table_header(table.rows[0])
    ordered = sorted(STRATEGIES, key=lambda name: as_float(overall[name], "mean_latency_ms"))
    for index, strategy in enumerate(ordered):
        row = overall[strategy]
        values = (
            LABELS[strategy],
            ms(as_float(row, "mean_latency_ms")),
            ms(as_float(row, "p95_latency_ms")),
            ms(as_float(row, "p99_latency_ms")),
            pct(as_float(row, "deadline_miss_rate")),
            pct(as_float(row, "completion_rate")),
            ms(as_float(row, "mean_decision_time_ms")),
        )
        cells = table.add_row().cells
        for column, (cell, value) in enumerate(zip(cells, values)):
            cell.text = value
            shade_cell(cell, LIGHT_GRAY if index % 2 else "FFFFFF")
            set_cell_border(cell)
            set_cell_margins(cell)
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if column == 0 else WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    set_run_font(run, size=8.7)


def build_document():
    overall, by_experiment = load_metrics()
    face_benchmark = load_face_benchmark()
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)
    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft JhengHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft JhengHei")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.16
    for style_name, size in (("Title", 24), ("Heading 1", 17), ("Heading 2", 13)):
        style = doc.styles[style_name]
        style.font.name = "Microsoft JhengHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft JhengHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = BLACK
        remove_paragraph_borders(style)
    add_page_number(section.footer.paragraphs[0])

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(8)
    remove_paragraph_borders(title)
    run = title.add_run("EdgeCloud 運算卸載實驗簡報講稿")
    set_run_font(run, size=24, bold=True, color=BLACK)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(14)
    run = subtitle.add_run("E1–E5、真實 InsightFace 1:N、八種策略、約 30 分鐘白話版本")
    set_run_font(run, size=14, color=RGBColor(31, 78, 121))
    add_body(doc, "這份講稿直接從研究介紹、實驗設計和結果開始。這次正式比較 E1 到 E5，共八種策略：local、edge、cloud、rule、state、DQN、DDQN 和 Smart EdgeOffload。人臉登入／註冊不再獨立做 E6，而是作為五組實驗的真實 workload。模型使用 InsightFace buffalo_sc、buffalo_s、buffalo_l，登入採 1:N identification，embedding template 放在 Cloud。")
    add_note(doc, "報告時看到圖，先說整體趨勢，再說一到兩個數字，最後說可能原因；不要把 simulator 的毫秒數當成真實設備承諾。")
    add_schedule_table(doc)

    add_section(doc, "一、研究介紹", "0:00–4:00", [
        "大家好，今天報告的是 EdgeCloud 的運算卸載實驗。問題很簡單：一個工作來到裝置時，到底要留在 local、送到 edge，還是送到 cloud 執行？真正困難的是，CPU 負載、排隊長度、頻寬和 RTT 都會隨時間改變。",
        "固定 edge 通常距離近，但 edge 也可能塞車；固定 cloud 有較大的運算能力，但會付出傳輸和 RTT。動態策略要在這些因素之間做取捨，而且決策本身也不能太慢。",
        "所以本研究不只問平均延遲誰最低，而是同時看端到端延遲、P95、deadline 違約率、決策時間，以及相對 clean reference 的 regret。我希望回答的是：不同策略在哪些情境有優勢？資料品質變差時誰比較穩？DQN 和 DDQN 的訓練差異是否值得？",
        "這次已先把真實模型 benchmark 接進來：影像經過 InsightFace 產生 embedding，再到 Cloud template registry 做 1:N cosine search。原始影像不寫入實驗 CSV，實驗只保存匿名任務、模型 profile、延遲和辨識統計。"
    ])

    add_section(doc, "二、實驗設計與策略範圍", "4:00–7:00", [
        "這次正式 runner 有八種策略。local、edge、cloud 是固定基準；rule 是固定門檻與固定 fallback；state 會估算每個節點的傳輸、等待和計算時間；DQN 與 DDQN 使用相同訓練分布但不同 target 更新方式；Smart EdgeOffload 使用開源參考專案的預測與決策元件，再由 adapter 接到本 simulator。",
        "DQN 和 DDQN 會在相同 task、相同 reward、相同 observation 上訓練，測試時凍結 checkpoint。這樣比較出來的差異，才比較能歸因於 DQN 與 Double DQN 的 target 設計，而不是資料不同。",
        "greedy oracle、外部 API 和 futurellm_mec 這一版不列入正式比較，避免把不在研究範圍的基準或非 deterministic 網路服務混進主要結果。Local 保留是因為臉部資料不離開裝置、離線登入和低頻寬情境都需要它作為實際基準。"
    ])
    add_figure(doc, PLOTS / "v3_dqn_ddqn_training_reward.png", "圖一  DQN 與 DDQN 的 episode reward；淡色是原始值，粗線是 rolling mean")

    add_section(doc, "三、為什麼 Rule 和 State 這樣設計", "7:00–10:00", [
        "Rule 不是計算三個地方誰真正最快，而是先做 eligibility filter。它仍然先檢查 local 的 CPU 和 queue；不符合才檢查 edge 的 CPU、queue、頻寬和 RTT，再檢查 cloud；全部不符合時依 edge、local、cloud fallback。這次 local 同時保留為正式的固定基準，方便分離觀察裝置端執行的代價；Rule 本身則仍然是可解釋的門檻式策略。這樣的好處是快、容易追蹤每一次決策，但代價是人工門檻和順序可能造成次佳選擇。",
        "這些欄位不是任意挑的。MEC survey 和 offloading comparison 反覆把 task size、CPU cycles、capacity、bandwidth、channel／RTT、transmission、queue 和 processing delay 放在同一個延遲模型中；EdgeCloudSim 的 sample orchestrator 也提供超過 80% utilization 就視為 edge overloaded 的可追溯 baseline。因此 0.80 附近的 edge CPU threshold 有開源專案參考，但本版實際採用 local 0.65、edge 0.75、cloud 0.85、queue 3/8、bandwidth 8/5 和 RTT 80/250，是為了配合新的節點 tier 做校準，不是文獻普遍常數。",
        "State 則用同一份 observation，對三個節點估算：estimated wait 加上 RTT 與 payload／bandwidth 的傳輸時間，再加上 compute cycles 除以有效 capacity。先過 deadline filter，再選最快者。如果沒有任何節點過 deadline，才選估計最小者並記錄違約。queue length 不再另外加一次，因為它已經透過 estimated wait 轉成時間，避免 double count。",
        "本批 reward 只放端到端延遲與 deadline 懲罰，因此能源、金錢、memory、GPU、packet loss 和 model cache 尚未放進主要決策。不是它們不重要，而是目前 simulator 沒有相應的量測模型；硬塞進去會產生假精確。"
    ])
    add_note(doc, "報告可引用：JNCA 2022 MEC offloading survey、MDPI 2023 offloading framework comparison、Springer 2021 deadline-constrained offloading、IEEE IoT 2021 queueing dynamics，以及 EdgeCloudSim／iFogSim 開源專案。精確門檻仍需 calibration split sweep 與實測校準。")

    add_section(doc, "四、五組實驗怎麼做", "10:00–12:00", [
        "固定 seed 是 20261128。E1 到 E5 一共有 49 個情境、16,400 筆策略任務結果；每個策略使用相同的任務、到達時間、節點 profile 和觀測擾動。主要看平均延遲、P50、P95、P99、deadline miss、throughput、completion rate、action distribution、延遲分解，以及 FAR、FNMR 和 system failure。DQN 和 DDQN 各訓練 200 個 episode，每個 episode 64 個任務。",
        "本版節點仍是 local 0 km；edge 約 1 km、120 Mbps、8 ms；cloud 約 100 km、30 Mbps、55 ms。真正的人臉 profile 則來自 LFW 上的 InsightFace benchmark：small 是 buffalo_sc、medium 是 buffalo_s、large 是 buffalo_l。三個 profile 的 embedding 都是 512 維，輸入與 inference latency 由實際 CPU 推論量測，再映射成 simulator 的 compute cycles。",
        "登入是 1:N identification：先產生 embedding，再搜尋 Cloud template registry；註冊是 embedding 產生後寫入 Cloud。E2 另外加入 0%、5%、30% 和 100% 的 registration mix。Local／Edge 在推論後還要把 embedding 傳到 Cloud，Cloud 則直接做 template search 或 write，這讓資料庫和同步成本進入端到端延遲。",
        "E1 是多因素衝突的單步決策；E2 是不同到達率、登入／註冊比例和排序下的長時間 queue competition；E3 是 periodic、ramp、burst、random walk 與 network drop recovery；E4 是觀測異常和 Edge／Cloud 故障；E5 是 DQN 與 DDQN 在沒有看過的流量、網路與容量設定下的泛化。"
    ])

    add_section(doc, "五、整體結果", "12:00–16:00", [
        f"先看整體。Cloud 的平均延遲是 {ms(as_float(overall['cloud'], 'mean_latency_ms'))} 毫秒，DDQN 是 {ms(as_float(overall['ddqn'], 'mean_latency_ms'))} 毫秒，DQN 是 {ms(as_float(overall['dqn'], 'mean_latency_ms'))} 毫秒。這一版因為真正加入 buffalo_s／buffalo_l 的 inference cost，Cloud 反而成為整體平均延遲最低的策略；DDQN 是學習策略中較好的結果。",
        f"Smart EdgeOffload 是 {ms(as_float(overall['smart_edgeoffload'], 'mean_latency_ms'))} 毫秒，State 是 {ms(as_float(overall['state'], 'mean_latency_ms'))} 毫秒，Rule 是 {ms(as_float(overall['rule'], 'mean_latency_ms'))} 毫秒。Local 是 {ms(as_float(overall['local'], 'mean_latency_ms'))} 毫秒，顯示真實 medium／large face inference 在低容量本地 CPU 上會形成長 queue。",
        "這張表不能只看平均值。Cloud 的 deadline miss 可能低，但它不是所有故障情境都可用；Local 具有隱私和離線價值，但延遲代價很高。對後續應用，我會把 Cloud 作為主 fallback，DDQN 作為學習決策候選，Smart EdgeOffload 作為動態環境候選，並保留 Local 作為資料不離端的安全模式。"
    ])
    add_summary_table(doc, overall)
    add_figure(doc, PLOTS / "v4_overall_bar_ci.png", "圖二  主流分組比較：平均延遲附 95% 信賴區間、P95 與 deadline 違約率")
    add_figure(doc, PLOTS / "v4_normalized_latency_heatmap.png", "圖三  正規化延遲熱圖：每組實驗的最佳策略為 100")
    add_figure(doc, PLOTS / "v4_latency_rank_heatmap.png", "圖四  排名熱圖：每組實驗的第 1 名最深綠")
    add_figure(doc, PLOTS / "v4_latency_ecdf.png", "圖五  經驗累積分布圖：觀察整個延遲分布，而不只看平均值")
    add_figure(doc, PLOTS / "v5_face_authentication_metrics.png", "圖六  1:N 人臉辨識：FAR、FNMR 與系統失敗分開統計")
    add_figure(doc, PLOTS / "v5_face_registry_scaling.png", "圖七  Cloud template registry 規模增加時的比對與回應成本")

    e1 = {s: by_experiment[("E1", s)] for s in STRATEGIES}
    add_section(doc, "六、E1：多因素衝突的單步決策", "16:00–18:30", [
        "E1 故意製造表面條件和真正完成時間互相衝突的場景，例如 edge RTT 很低但 queue 很長、cloud capacity 快但 bandwidth 不好。這組主要看策略能不能把多個因素放在一起。",
        f"E1 中 State 的平均延遲是 {ms(as_float(e1['state'], 'mean_latency_ms'))} 毫秒，deadline 違約率 {pct(as_float(e1['state'], 'deadline_miss_rate'))}；DQN 是 {ms(as_float(e1['dqn'], 'mean_latency_ms'))} 毫秒，DDQN 是 {ms(as_float(e1['ddqn'], 'mean_latency_ms'))} 毫秒。這組能直接看出：在觀測乾淨、情境較短時，成本公式與學習器的差距有多大。",
        f"Rule 是 {ms(as_float(e1['rule'], 'mean_latency_ms'))} 毫秒。這不是說 Rule 沒有用，而是它本來就不保證找最快；它的價值是作為低成本、可解釋的安全 baseline。"
    ], (PLOTS / "e1_scenario_metrics.png", "圖八  E1 各衝突情境的延遲與 deadline 表現"))

    e2 = {s: by_experiment[("E2", s)] for s in STRATEGIES}
    add_section(doc, "七、E2：不同負載與長時間排隊", "18:30–21:30", [
        "E2 改變到達率、任務排序和急件比例，讓前一個 action 影響後續 queue。這一組不是只測某一個 task 的選擇，而是看策略在連續工作下會不會把系統帶進 saturation。",
        f"State 的平均延遲是 {ms(as_float(e2['state'], 'mean_latency_ms'))} 毫秒，DQN 是 {ms(as_float(e2['dqn'], 'mean_latency_ms'))} 毫秒，DDQN 是 {ms(as_float(e2['ddqn'], 'mean_latency_ms'))} 毫秒，Cloud 是 {ms(as_float(e2['cloud'], 'mean_latency_ms'))} 毫秒。這些數字可以直接比較學習策略是否能跟成本估算和固定 cloud 競爭。",
        f"Rule 和 Smart EdgeOffload 的延遲分別是 {ms(as_float(e2['rule'], 'mean_latency_ms'))} 與 {ms(as_float(e2['smart_edgeoffload'], 'mean_latency_ms'))} 毫秒，說明它們能分流，但在所有負載階段都不一定選到最有效率的節點。"
    ], (PLOTS / "e2_load_phase_lines.png", "圖九  E2 不同到達率與負載階段的延遲與 deadline 表現"))

    e3 = {s: by_experiment[("E3", s)] for s in STRATEGIES}
    add_section(doc, "八、E3：動態環境", "21:30–24:00", [
        "E3 讓背景負載和網路條件隨時間變化，包含週期、逐步升高、突發和 random walk。它測的是 response、recovery 和在變動中的穩定性；DQN 與 DDQN 沒有額外 history encoder，所以不能把它們說成已經完整預測未來。",
        f"Cloud 的平均延遲是 {ms(as_float(e3['cloud'], 'mean_latency_ms'))} 毫秒，DQN 是 {ms(as_float(e3['dqn'], 'mean_latency_ms'))} 毫秒，DDQN 是 {ms(as_float(e3['ddqn'], 'mean_latency_ms'))} 毫秒，State 是 {ms(as_float(e3['state'], 'mean_latency_ms'))} 毫秒。Smart EdgeOffload 是 {ms(as_float(e3['smart_edgeoffload'], 'mean_latency_ms'))} 毫秒，說明預測對部分變化有幫助，但遇到突發時仍會有誤差。",
        "因此動態環境的工程結論是：保留 cloud 作容量保底，同時用快速狀態或學習決策器把一般任務分流。"
    ], (PLOTS / "e3_task_latency_traces.png", "圖十  E3 動態環境下的 task latency trace"))

    e4 = {s: by_experiment[("E4", s)] for s in STRATEGIES}
    add_section(doc, "九、E4：觀測資料變差時的穩健性", "24:00–26:30", [
        "E4 加入 100、500、1000 毫秒的 state age、5%、10%、20% 的 measurement error、missing bandwidth、unknown capacity，以及 compound anomaly。這組很接近真實系統：監控資料可能晚到、欄位可能缺失，策略不應只在乾淨 observation 才有效。",
        f"DQN 平均延遲是 {ms(as_float(e4['dqn'], 'mean_latency_ms'))} 毫秒，deadline miss {pct(as_float(e4['dqn'], 'deadline_miss_rate'))}；DDQN 是 {ms(as_float(e4['ddqn'], 'mean_latency_ms'))} 毫秒，違約率 {pct(as_float(e4['ddqn'], 'deadline_miss_rate'))}；Cloud 是 {ms(as_float(e4['cloud'], 'mean_latency_ms'))} 毫秒，違約率 {pct(as_float(e4['cloud'], 'deadline_miss_rate'))}。相對地 State 上升到 {ms(as_float(e4['state'], 'mean_latency_ms'))} 毫秒，違約率 {pct(as_float(e4['state'], 'deadline_miss_rate'))}；Rule 是 {ms(as_float(e4['rule'], 'mean_latency_ms'))} 毫秒，違約率 {pct(as_float(e4['rule'], 'deadline_miss_rate'))}。",
        "這個結果支持一個重要判斷：State 和 Rule 很依賴 observation 的正確性。未來若要把它們接到臉部登入，除了輸出 CPU 和 bandwidth，也要保留 state age、missing mask、測量誤差和 fallback reason；否則看到一個數字，卻不知道它是不是過期的。"
    ], (PLOTS / "e4_robustness.png", "圖十一  E4 過期、錯誤、缺失、節點故障下的穩健性"))

    e5 = {s: by_experiment[("E5", s)] for s in STRATEGIES}
    add_section(doc, "十、E5：未見環境的泛化能力", "26:30–29:00", [
        "E5 讓 DQN 和 DDQN 在 train-like workload 之外，面對低到達率、高到達率、複雜排序、突發、過期狀態和不同 capacity。測試時 checkpoint 凍結，不再更新，目的是看它們是否只是記住訓練條件。",
        f"E5 中 DQN 的平均延遲是 {ms(as_float(e5['dqn'], 'mean_latency_ms'))} 毫秒，DDQN 是 {ms(as_float(e5['ddqn'], 'mean_latency_ms'))} 毫秒，Cloud 是 {ms(as_float(e5['cloud'], 'mean_latency_ms'))} 毫秒，State 是 {ms(as_float(e5['state'], 'mean_latency_ms'))} 毫秒。這張表可以看出兩個學習器在分布改變後是否出現不同退化。",
        "但這不是泛化已經完成的證明。未來仍要增加不同模型大小、不同 concurrency、真實 network trace 和多個 random seeds。對實際部署，還要加 deadline guard：如果觀測品質太差或 DQN/DDQN 信心不足，就回到 State 或 Cloud。"
    ], (PLOTS / "v2_e5_generalization.png", "圖十二  E5 未見工作負載與環境下的泛化結果"))

    add_section(doc, "十一、結論", "29:00–30:00", [
        "今天的結論有四點。第一，加入真實 InsightFace benchmark 後，Cloud 是整體平均延遲最低的簡單基準，DDQN 是學習策略中較好的候選；Smart EdgeOffload 在動態情境仍值得保留。第二，1:N 人臉登入的端到端延遲必須把 capture、decision、transfer、queue、embedding inference、Cloud matching 和 response 放在一起看。第三，FAR／FNMR 和 system failure 必須分開，拒絕冒用者是正確安全行為，不是系統故障。第四，Rule 和 State 的欄位有 MEC offloading 文獻和 EdgeCloudSim／iFogSim 專案的結構依據，但精確門檻仍屬本研究校準值。",
        "如果下一步接相機 UI，我會先以 Cloud 作可靠 fallback，DDQN 作為可訓練的卸載候選，Smart EdgeOffload 作為動態環境候選，Local 作為隱私與離線模式。正式部署前還要在目標硬體重測 buffalo_sc／buffalo_s／buffalo_l、相機解析度、database vector search、liveness 和 timeout；目前 LFW 結果只能支持研究流程，不能直接宣稱產品安全性。謝謝大家。"
    ])
    add_note(doc, "主要依據：MEC offloading surveys 與 deadline／queueing 研究；EdgeCloudSim、iFogSim 及 Smart EdgeOffload 開源參考實作。報告中的門檻數值是 controlled calibration points，不應直接寫成特定地區或硬體的真實規格。")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build_document())
