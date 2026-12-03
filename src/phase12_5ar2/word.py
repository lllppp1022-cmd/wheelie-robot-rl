"""Build the Phase 12.5A-R2 report with native Word tables and chapter index."""
from datetime import datetime
import json
from pathlib import Path
import sys

from docx import Document
from docx.shared import RGBColor

from ..phase12_3.word import docx
from ..phase12_4_4.word import style_table


def build(path,dest):
    data=json.loads(path.read_text(encoding="utf8"))
    docx(dest,**data)
    document=Document(dest)
    for name,color in (("Title","173550"),("Subtitle","3F607D"),("Heading 1","173550"),("Header","50677B")):
        document.styles[name].font.color.rgb=RGBColor.from_string(color)
    document.paragraphs[0].text="科研技术报告    /    PHASE 12.5A-R2"
    document.paragraphs[1].text=data["title"].replace("强化学习与","强化学习\n与")
    document.paragraphs[3].text="Wheelie Robot RL\n"+datetime.now().strftime("%Y 年 %m 月 %d 日")
    document.sections[0].header.paragraphs[0].text="WHEELIE ROBOT RL    /    PHASE 12.5A-R2    渐进课程与条件化速度跟踪"
    for p in document.paragraphs:
        if p.text.startswith(("第 6 章","第 9 章","第 11 章","第 13 章")):
            p.paragraph_format.page_break_before=False
        if p.text.startswith("关键词"):
            p.text="关键词　MuJoCo、纯 PPO、双轮支撑、独立速度技能、状态连续性、轮地接触。"
        for field in p._p.xpath(".//w:instrText"):
            if field.text.strip().startswith("PAGEREF"):
                field.text=field.text.rstrip()+r" \h "
    for table in document.tables:
        style_table(table)
    document.save(dest)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:3]))
