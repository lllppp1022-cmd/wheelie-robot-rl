"""Use the project's Word template with Phase 12.4 cover and running headings."""
import json
from pathlib import Path
import sys

from docx import Document

from ..phase12_3.word import docx


def build(specification,target):
    docx(target,**specification)
    d=Document(target)
    d.sections[0].header.paragraphs[0].text="WHEELIE ROBOT RL      /      PHASE 12.4                        自主动态起立与连续接管"
    first=d.paragraphs[0]
    first.text="科研技术报告    /    PHASE 12.4"
    for par in d.paragraphs:
        if par.text.startswith("关键词"):
            par.text="关键词　动态起立、双轮平衡、纯 PPO、接触动力学、执行器历史、技能接管。"
        if par.style.name=="Heading 1" and par.text.startswith(("第 4 章","第 8 章","第 12 章")):
            par.paragraph_format.page_break_before=True
    for table in d.tables:
        for cell in table.rows[0].cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next=True
    d.core_properties.subject="四轮机器人动态起立与冻结策略连续接管评估"
    d.save(target)


if __name__=="__main__":
    source=Path(sys.argv[1])
    target=Path(sys.argv[2])
    build(json.loads(source.read_text(encoding="utf-8")),target)
