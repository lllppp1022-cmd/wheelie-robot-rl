"""Format the generated evidence with A4 paging and a linked chapter index."""
from datetime import datetime
import json
from pathlib import Path
import sys

from docx import Document
from ..phase12_3.word import docx


def build(source,target):
    data=json.loads(source.read_text(encoding="utf8"))
    docx(target,**data)
    d=Document(target)
    d.paragraphs[0].text="科研技术报告    /    PHASE 12.4.3"
    d.paragraphs[3].text="Wheelie Robot RL\n"+datetime.now().strftime("%Y 年 %m 月 %d 日")
    d.sections[0].header.paragraphs[0].text="WHEELIE ROBOT RL    /    PHASE 12.4.3              任务相关执行器再辨识与动态技能"
    for p in d.paragraphs:
        if p.text.startswith("关键词"):
            p.text="关键词　执行器再辨识、自由递推、技能迁移、域随机化、低速双轮平衡。"
        if p.style.name=="Heading 1" and p.text.startswith(("第 ","附录")):
            p.paragraph_format.page_break_before=True
    d.save(target)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:3]))
