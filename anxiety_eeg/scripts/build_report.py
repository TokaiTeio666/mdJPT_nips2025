"""Build a polished HTML and DOCX version of the final report.

Usage:  python scripts/build_report.py
Outputs: report/结题报告.html, report/结题报告.docx, report/reference.docx
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
MD = REPORT / "结题报告.md"
CSS = REPORT / "style.css"
HTML = REPORT / "结题报告.html"
DOCX = REPORT / "结题报告.docx"
REFERENCE = REPORT / "reference.docx"

BODY_CN = "宋体"
HEAD_CN = "黑体"
LATIN = "Times New Roman"
ACCENT = RGBColor(0x1F, 0x4E, 0x79)
ACCENT2 = RGBColor(0x2B, 0x56, 0x9B)
MUTED = RGBColor(0x5B, 0x65, 0x72)


def _east_asia(style, name: str) -> None:
    style.font.name = name
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)


def _east_asia_run(run, name: str) -> None:
    run.font.name = name
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)


def _style(doc, name, *, size=None, bold=None, color=None, cn=BODY_CN,
           before=None, after=None, line=None, align=None, italic=None):
    try:
        st = doc.styles[name]
    except KeyError:
        st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
    _east_asia(st, cn)
    if size is not None:
        st.font.size = Pt(size)
    if bold is not None:
        st.font.bold = bold
    if italic is not None:
        st.font.italic = italic
    if color is not None:
        st.font.color.rgb = color
    pf = st.paragraph_format
    if before is not None:
        pf.space_before = Pt(before)
    if after is not None:
        pf.space_after = Pt(after)
    if line is not None:
        pf.line_spacing = line
    if align is not None:
        pf.alignment = align
    return st


def make_reference() -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    sec.left_margin = Cm(2.4)
    sec.right_margin = Cm(2.0)

    _style(doc, "Normal", size=11, cn=BODY_CN, line=1.5, after=4,
           align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    _style(doc, "Body Text", size=11, cn=BODY_CN, line=1.5, after=4)
    _style(doc, "First Paragraph", size=11, cn=BODY_CN, line=1.5, after=4)
    _style(doc, "Compact", size=10.5, cn=BODY_CN, line=1.35, after=2)
    _style(doc, "Title", size=18, bold=True, color=ACCENT, cn=HEAD_CN,
           before=110, after=14, line=1.3, align=WD_ALIGN_PARAGRAPH.CENTER)
    _style(doc, "Subtitle", size=15, bold=False, italic=False, color=ACCENT2, cn=HEAD_CN,
           before=0, after=18, line=1.4, align=WD_ALIGN_PARAGRAPH.CENTER)
    _style(doc, "Author", size=11.5, cn=BODY_CN, before=4, after=4,
           align=WD_ALIGN_PARAGRAPH.CENTER)
    _style(doc, "Date", size=11, cn=BODY_CN, before=2, after=30,
           align=WD_ALIGN_PARAGRAPH.CENTER)
    _style(doc, "Heading 1", size=17, bold=True, color=ACCENT, cn=HEAD_CN,
           before=6, after=10, line=1.35)
    _style(doc, "Heading 2", size=14, bold=True, color=ACCENT2, cn=HEAD_CN,
           before=16, after=6, line=1.4)
    _style(doc, "Heading 3", size=12, bold=True, color=ACCENT, cn=HEAD_CN,
           before=12, after=4, line=1.4)
    _style(doc, "Heading 4", size=11, bold=True, color=ACCENT, cn=HEAD_CN,
           before=10, after=3)
    _style(doc, "TOC Heading", size=16, bold=True, color=ACCENT, cn=HEAD_CN,
           before=0, after=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    _style(doc, "Image Caption", size=9.5, cn=BODY_CN, color=MUTED,
           before=2, after=10, line=1.4, align=WD_ALIGN_PARAGRAPH.CENTER)
    _style(doc, "Table Caption", size=9.5, cn=BODY_CN, color=MUTED,
           before=4, after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    _style(doc, "Caption", size=9.5, cn=BODY_CN, color=MUTED,
           align=WD_ALIGN_PARAGRAPH.CENTER)

    # Page break before every top-level section and before the TOC page.
    for name in ("Heading 1", "TOC Heading"):
        st = doc.styles[name]
        st.paragraph_format.page_break_before = True

    doc.save(REFERENCE)
    print("reference ->", REFERENCE)


def run_pandoc(*args: str) -> None:
    pandoc = shutil.which("pandoc")
    if not pandoc:
        raise SystemExit("pandoc not found on PATH")
    cmd = [pandoc, str(MD), "--resource-path", str(REPORT),
           "--from", "markdown+tex_math_dollars-implicit_figures"]
    cmd += list(args)
    print("pandoc", " ".join(cmd[1:]))
    subprocess.run(cmd, check=True, cwd=ROOT)


def _shade(cell, fill: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    for tag, attr, text in (
        ("w:fldChar", "begin", None),
        ("w:instrText", "PAGE", None),
        ("w:fldChar", "separate", None),
        ("w:t", None, "1"),
        ("w:fldChar", "end", None),
    ):
        el = OxmlElement(tag)
        if tag == "w:fldChar":
            el.set(qn("w:fldCharType"), attr)
        elif tag == "w:instrText":
            el.set(qn("xml:space"), "preserve")
            el.text = " PAGE "
        elif tag == "w:t":
            el.text = text
        run._r.append(el)


def polish_docx() -> None:
    doc = Document(DOCX)
    doc.core_properties.title = "基于跨被试脑电表征对齐的大学生亚临床焦虑量化研究"
    doc.core_properties.author = "吕秋阳（指导教师：潘家辉）"
    doc.core_properties.subject = "大学生创新创业训练计划项目结题报告"

    # page numbers in the footer
    for sec in doc.sections:
        footer = sec.footer
        p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        _add_page_number(p)

    # make Word refresh the TOC field on open
    settings = doc.settings.element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)

    for table in doc.tables:
        try:
            table.style = doc.styles["Table Grid"]
        except KeyError:
            pass
        table.autofit = True
        for r, row in enumerate(table.rows):
            if r == 0:
                trPr = row._tr.get_or_add_trPr()
                tblHeader = OxmlElement("w:tblHeader")
                tblHeader.set(qn("w:val"), "true")
                trPr.append(tblHeader)
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1)
                    p.paragraph_format.line_spacing = 1.15
                    for run in p.runs:
                        run.font.size = Pt(9.5)
                        _east_asia_run(run, BODY_CN)
                if r == 0:
                    _shade(cell, "EEF4FB")
                    for p in cell.paragraphs:
                        for run in p.runs:
                            run.font.bold = True
                            run.font.color.rgb = ACCENT

    import re

    for p in doc.paragraphs:
        if p.style.name in ("Image Caption", "Table Caption", "Caption"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if p.style.name.lower().startswith(("source code", "code", "verbatim")):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.1
            p.paragraph_format.space_after = Pt(2)
            for run in p.runs:
                run.font.size = Pt(8.5)
                run.font.name = "Consolas"
        if re.match(r"^\[\d+\]", p.text.strip()):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    doc.save(DOCX)
    print("docx ->", DOCX)


def main() -> None:
    if not MD.exists():
        raise SystemExit(f"missing {MD}")
    make_reference()
    run_pandoc(
        "--standalone", "--toc", "--toc-depth=3",
        "--css", str(CSS),
        "--embed-resources",
        "--metadata", "linkcolor=#2b6cb0",
        "-o", str(HTML),
    )
    run_pandoc(
        "--standalone", "--toc", "--toc-depth=3",
        "--reference-doc", str(REFERENCE),
        "-o", str(DOCX),
    )
    polish_docx()


if __name__ == "__main__":
    main()
