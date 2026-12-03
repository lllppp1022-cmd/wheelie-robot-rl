"""Reuse the project's A4 report formatting for the two Phase 12.5A reports."""
from datetime import datetime
import json
from pathlib import Path
import sys

from docx import Document
from docx.shared import RGBColor

from ..phase12_3.word import docx
from ..phase12_4_4.word import style_table


def build(source, dest):
    data = json.loads(source.read_text(encoding="utf8"))
    label = data.pop("label", "PHASE 12.5A")
    docx(dest, **data)
    doc = Document(dest)
    for style, color in (("Title", "173550"), ("Heading 1", "173550"), ("Subtitle", "3F607D"), ("Header", "50677B")):
        doc.styles[style].font.color.rgb = RGBColor.from_string(color)
    doc.paragraphs[0].text = f"科研技术报告    /    {label}"
    title = data["title"].replace("建模与物理", "建模\n与物理").replace("固化与目标", "固化\n与目标")
    doc.paragraphs[1].text = title
    doc.paragraphs[3].text = "Wheelie Robot RL\n" + datetime.now().strftime("%Y 年 %m 月 %d 日")
    doc.sections[0].header.paragraphs[0].text = f"WHEELIE ROBOT RL    /    {label}    {data['subtitle']}"
    for p in doc.paragraphs:
        if p.text.startswith("关键词"):
            p.text = "关键词　MuJoCo、双轮平衡、纵向速度、学习型执行器、独立评测。"
        for instruction in p._p.xpath(".//w:instrText"):
            if instruction.text.strip().startswith("PAGEREF"):
                instruction.text = instruction.text.rstrip() + r" \h "
    for table in doc.tables:
        style_table(table)
    doc.save(dest)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:3]))
