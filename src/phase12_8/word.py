"""Typeset the Phase 12.8 report with native Word fields."""
import json
from pathlib import Path
import sys

from docx import Document
from docx.oxml import OxmlElement
from docx.shared import Pt
from docx.oxml.ns import qn
from ..phase12_3.word import docx

def build(source,dest):
    data=json.loads(source.read_text(encoding="utf8"))
    docx(dest,**data)
    d=Document(dest)
    d.paragraphs[0].text="科研技术报告　/　PHASE 12.8"
    d.paragraphs[1].text=data["title"]
    d.paragraphs[3].text="Wheelie Robot RL　/　三维鲁棒动态控制"
    d.sections[0].header.paragraphs[0].text="WHEELIE ROBOT RL　 /　 PHASE 12.8　　三维鲁棒动态控制与多技能系统"
    for p in d.paragraphs:
        if p.text.startswith("关键词"):p.text="关键词　纯 PPO、差动控制、复杂地形、预计接触时间、非线性执行器"
        if p.style.name=="Heading 1" and p.text.startswith("第 "):
            p.paragraph_format.page_break_before=False
    header=next(p for p in d.paragraphs if p.text.strip()=="目录")
    header.style="Subtitle"
    if header.runs:header.runs[0].font.size=Pt(17)
    p=header._p.getnext()
    while p is not None and p.xpath(".//w:instrText[contains(text(),'PAGEREF')]"):
        child=p.getnext();p.getparent().remove(p);p=child
    field=OxmlElement("w:fldSimple")
    field.set(qn("w:instr"),'TOC \\o "1-1" \\h \\z \\u')
    line=OxmlElement("w:p")
    line.append(field)
    header._p.addnext(line)
    for table in d.tables:
        for row_index,row in enumerate(table.rows):
            if row_index==0 or (len(table.rows)<=4 and row_index<len(table.rows)-1):
                for cell in row.cells:
                    for paragraph in cell.paragraphs:
                        paragraph.paragraph_format.keep_with_next=True
    d.save(dest)
if __name__=="__main__":build(*map(Path,sys.argv[1:3]))
