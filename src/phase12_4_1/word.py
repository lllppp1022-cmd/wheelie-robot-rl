"""Render the Phase 12.4.1 research specification using the project Word styles."""
import json
from pathlib import Path
import sys

from docx import Document

from ..phase12_3.word import docx


def build(specification, target):
    docx(target, **specification)
    document = Document(target)
    document.core_properties.subject = "真实动态末态捕获与 PPO 双技能协调"
    document.sections[0].header.paragraphs[0].text = (
        "WHEELIE ROBOT RL    /    PHASE 12.4.1                             真实动态末态捕获与技能协调")
    document.paragraphs[0].text = "科研技术报告    /    PHASE 12.4.1"
    document.paragraphs[1].text = "基于学习型执行器的\n四轮机器人动态平衡控制研究"
    for paragraph in document.paragraphs:
        if paragraph.text.startswith("关键词"):
            paragraph.text = "关键词　动态起立、末态捕获、纯 PPO、执行器历史、技能接管、模型间迁移。"
        if paragraph.style.name == "Heading 1" and paragraph.text.startswith(
                ("第 3 章", "第 4 章", "第 5 章", "第 6 章", "第 7 章", "第 8 章",
                 "第 9 章", "第 10 章", "第 11 章", "第 12 章", "第 13 章")):
            paragraph.paragraph_format.page_break_before = True
    for table in document.tables:
        for cell in table.rows[0].cells:
            cell.paragraphs[0].paragraph_format.keep_with_next = True
    document.save(target)


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:3])
    build(json.loads(source.read_text(encoding="utf-8")), target)
