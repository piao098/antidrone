from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research" / "proposal.md"
OUTPUT = ROOT / "research" / "proposal.docx"
FIGURE = ROOT / "research" / "proposal_route.png"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=90, start=110, bottom=90, end=110) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_east_asia(run, font_name: str) -> None:
    run.font.name = font_name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), font_name)
    run._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)


def create_route_figure(path: Path) -> None:
    width, height = 1700, 2100
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    bold_path = Path("C:/Windows/Fonts/msyhbd.ttc")
    body = ImageFont.truetype(str(font_path), 40)
    small = ImageFont.truetype(str(font_path), 32)
    bold = ImageFont.truetype(str(bold_path if bold_path.exists() else font_path), 44)
    title = ImageFont.truetype(str(bold_path if bold_path.exists() else font_path), 52)

    draw.text((width // 2, 55), "研究技术路线", fill="#000000", font=title, anchor="ma")
    boxes = [
        ("开源传感器前端", "RGB  红外  毫米波雷达  LiDAR  RF"),
        ("单时刻报告预处理", "时间筛选  坐标转换  单目标关联  可观测性判断"),
        ("报告编码与健康估计", "传感器适配器  共享集合编码  偏差  协方差  可靠性"),
        ("相关性约束概率融合", "显式相关性估计  协方差交集后备  三维位置与协方差"),
        ("可信度与泛化评价", "RMSE  NLL  NEES  覆盖率  留一型号天气设备故障"),
        ("轨迹工程验证", "IMM-UKF生成平滑航迹和速度  不作为主要创新"),
    ]
    x0, x1 = 180, width - 180
    top = 175
    box_h = 235
    gap = 78
    for idx, (heading, detail) in enumerate(boxes):
        y0 = top + idx * (box_h + gap)
        y1 = y0 + box_h
        fill = "#EAF2F8" if idx % 2 == 0 else "#F4F6F7"
        draw.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=fill, outline="#1F4E78", width=4)
        draw.text((width // 2, y0 + 58), heading, fill="#000000", font=bold, anchor="ma")
        draw.text((width // 2, y0 + 142), detail, fill="#333333", font=small, anchor="ma")
        if idx < len(boxes) - 1:
            cx = width // 2
            ay0 = y1 + 8
            ay1 = y1 + gap - 10
            draw.line((cx, ay0, cx, ay1), fill="#1F4E78", width=6)
            draw.polygon([(cx, ay1 + 12), (cx - 15, ay1 - 13), (cx + 15, ay1 - 13)], fill="#1F4E78")
    img.save(path, dpi=(220, 220))


def configure_styles(doc: Document) -> None:
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.line_spacing = 1.4
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.first_line_indent = Pt(21)

    title = styles["Title"]
    title.font.name = "Times New Roman"
    title.font.size = Pt(22)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    title.paragraph_format.space_after = Pt(18)
    title_ppr = title._element.get_or_add_pPr()
    title_border = title_ppr.find(qn("w:pBdr"))
    if title_border is not None:
        title_ppr.remove(title_border)

    for style_name, size, font in [
        ("Heading 1", 15, "黑体"),
        ("Heading 2", 12.5, "黑体"),
        ("Heading 3", 11, "黑体"),
    ]:
        style = styles[style_name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), font)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(8 if style_name != "Heading 1" else 12)
        style.paragraph_format.space_after = Pt(4)


def add_cover(doc: Document, title_text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(58)
    r = p.add_run("硕士学位论文开题报告")
    set_east_asia(r, "黑体")
    r.font.size = Pt(20)
    r.font.bold = True

    p = doc.add_paragraph(style="Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(68)
    p.add_run(title_text)

    table = doc.add_table(rows=7, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Cm(4.2)
    table.columns[1].width = Cm(9.6)
    fields = [
        ("培养单位", "____________________________"),
        ("学科专业", "____________________________"),
        ("研究方向", "多传感器融合与智能感知"),
        ("研究生", "____________________________"),
        ("学号", "____________________________"),
        ("指导教师", "____________________________"),
        ("开题日期", "2026年12月"),
    ]
    for i, (label, value) in enumerate(fields):
        table.cell(i, 0).text = label
        table.cell(i, 1).text = value
        for j in range(2):
            cell = table.cell(i, j)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, 100, 150, 100, 150)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if j == 0 else WD_ALIGN_PARAGRAPH.LEFT
            for run in cell.paragraphs[0].runs:
                set_east_asia(run, "宋体")
                run.font.size = Pt(12)
                if j == 0:
                    run.font.bold = True
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    table = doc.add_table(rows=1, cols=len(rows[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = True
    header = table.rows[0]
    set_repeat_table_header(header)
    for i, text in enumerate(rows[0]):
        cell = header.cells[i]
        cell.text = text
        set_cell_shading(cell, "1F4E78")
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(cell, 45, 65, 45, 65)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in p.runs:
            set_east_asia(run, "黑体")
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
            run.font.size = Pt(9)
    for row_index, row in enumerate(rows[1:]):
        cells = table.add_row().cells
        for col_index, text in enumerate(row):
            cell = cells[col_index]
            cell.text = text
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, 45, 65, 45, 65)
            if row_index % 2 == 1:
                set_cell_shading(cell, "F3F7FA")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if len(text) < 18 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            for run in p.runs:
                set_east_asia(run, "宋体")
                run.font.size = Pt(9)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_rich_paragraph(doc: Document, text: str, style=None, indent=True) -> None:
    p = doc.add_paragraph(style=style)
    if not indent:
        p.paragraph_format.first_line_indent = Pt(0)
    parts = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = p.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = p.add_run(part[1:-1])
            set_east_asia(run, "等线")
            run.font.size = Pt(10.5)
        else:
            p.add_run(part)
    if re.match(r"^\[\d+\]", text):
        p.paragraph_format.left_indent = Cm(0.74)
        p.paragraph_format.first_line_indent = Cm(-0.74)
        p.paragraph_format.line_spacing = 1.05
        p.paragraph_format.space_after = Pt(1)
        for run in p.runs:
            run.font.size = Pt(9.5)
    return p


def parse_markdown(doc: Document, text: str) -> None:
    lines = text.splitlines()
    i = 0
    first_title_skipped = False
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1
            continue
        if line == "[[TECH_ROUTE]]":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Pt(0)
            p.add_run().add_picture(str(FIGURE), width=Inches(5.0))
            cap = doc.add_paragraph("图1 研究技术路线")
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.paragraph_format.first_line_indent = Pt(0)
            cap.paragraph_format.space_after = Pt(3)
            i += 1
            continue
        if line == "# 导师意见与开题小组意见":
            page_break = doc.add_paragraph()
            page_break.add_run().add_break(WD_BREAK.PAGE)
            doc.add_paragraph(line[2:], style="Heading 1")
            i += 1
            continue
        if line.startswith("# "):
            if not first_title_skipped:
                first_title_skipped = True
            else:
                doc.add_paragraph(line[2:], style="Heading 1")
            i += 1
            continue
        if line.startswith("## "):
            doc.add_paragraph(line[3:], style="Heading 2")
            i += 1
            continue
        if line.startswith("### "):
            doc.add_paragraph(line[4:], style="Heading 3")
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                raw = lines[i].strip()
                cells = [c.strip() for c in raw.strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in cells):
                    rows.append(cells)
                i += 1
            add_table(doc, rows)
            continue
        if re.match(r"^\d+\.\s", line):
            p = add_rich_paragraph(doc, line, indent=False)
            p.paragraph_format.left_indent = Cm(0.74)
            p.paragraph_format.first_line_indent = Cm(-0.74)
            p.paragraph_format.space_after = Pt(2)
            i += 1
            continue
        if line.startswith("- "):
            p = add_rich_paragraph(doc, line[2:], style="List Bullet", indent=False)
            p.paragraph_format.space_after = Pt(2)
            i += 1
            continue
        if line.startswith("**") and line.endswith("**"):
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Pt(0)
            run = p.add_run(line[2:-2])
            run.bold = True
            i += 1
            continue
        add_rich_paragraph(doc, line)
        i += 1


def build() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    title = text.splitlines()[0].removeprefix("# ").strip()
    create_route_figure(FIGURE)
    doc = Document()
    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.3)
    section.left_margin = Cm(2.8)
    section.right_margin = Cm(2.5)
    configure_styles(doc)
    add_cover(doc, title)
    parse_markdown(doc, text)

    for sec in doc.sections:
        add_page_number(sec.footer.paragraphs[0])
        sec.footer_distance = Cm(1.2)

    core = doc.core_properties
    core.title = title
    core.subject = "硕士学位论文开题报告"
    core.author = ""
    core.keywords = "反无人机侦查, 多传感器融合, 单时刻定位, 不确定性估计"
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
