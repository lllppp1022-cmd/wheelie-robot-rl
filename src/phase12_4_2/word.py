"""Preserve the Chinese research layout and update the current study metadata."""
import json
from datetime import datetime
from pathlib import Path
import sys

from docx import Document

from ..phase12_3.word import docx


def build(spec,target):
    docx(target,**spec)
    d=Document(target)
    d.core_properties.subject="自然四轮起立继续 PPO 与捕获协同"
    d.sections[0].header.paragraphs[0].text="WHEELIE ROBOT RL    /    PHASE 12.4.2                       自然四轮起立与捕获协同"
    d.paragraphs[0].text="科研技术报告    /    PHASE 12.4.2"
    d.paragraphs[3].text="Wheelie Robot RL\n"+datetime.now().strftime("%Y 年 %m 月 %d 日")
    for p in d.paragraphs:
        if p.text.startswith("关键词"):
            p.text="关键词　自然四轮、继续 PPO、执行器误差、捕获反馈、技能协同、模型间迁移。"
        if p.style.name=="Heading 1" and any(p.text.startswith(f"第 {i} 章") for i in range(3,16)):
            p.paragraph_format.page_break_before=True
        if p.style.name=="Heading 1" and p.text.startswith("附录"):
            p.paragraph_format.page_break_before=True
    for table in d.tables:
        for cell in table.rows[0].cells:
            cell.paragraphs[0].paragraph_format.keep_with_next=True
    d.save(target)


if __name__=="__main__":
    src,target=map(Path,sys.argv[1:3])
    build(json.loads(src.read_text(encoding="utf-8")),target)
