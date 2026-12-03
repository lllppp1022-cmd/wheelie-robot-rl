"""Create the final research and portfolio reports with native Word fields."""
import json
from pathlib import Path
import sys
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from ..phase12_3.word import docx

def build(source,dest):
    data=json.loads(source.read_text(encoding="utf8"))
    english=data.pop("abstract_en",None)
    docx(dest,**data)
    d=Document(dest)
    career="career_word" in source.name
    version="FINAL RELEASE V1.0" if source.name=="v1_word_source.json" else "PHASE 13.0"
    d.paragraphs[0].text=("项目技术介绍" if career else "综合科研报告")+"　/　"+version
    d.paragraphs[1].text=data["title"]
    d.paragraphs[3].text="Wheelie Robot RL  ·  20 kg MuJoCo 研究模型"
    d.sections[0].header.paragraphs[0].text=f"WHEELIE ROBOT RL  /  {version}   冻结策略与实时控制"
    for p in d.paragraphs:
        if p.text.startswith("关键词"):p.text="关键词　MuJoCo、PPO、学习型执行器、差动转向、技能接管"
        if p.style.name=="Heading 1":p.paragraph_format.page_break_before=False
    head=next(p for p in d.paragraphs if p.text.strip()=="目录")
    if english:
        head.insert_paragraph_before("Abstract","Heading 1")
        head.insert_paragraph_before(english)
    head.style="Subtitle"
    if head.runs:head.runs[0].font.size=Pt(17)
    p=head._p.getnext()
    while p is not None and p.xpath(".//w:instrText[contains(text(),'PAGEREF')]"):
        after=p.getnext();p.getparent().remove(p);p=after
    item=OxmlElement("w:p")
    field=OxmlElement("w:fldSimple")
    field.set(qn("w:instr"),'TOC \\o "1-1" \\h \\z \\u')
    item.append(field);head._p.addnext(item)
    for t in d.tables:
        for j,row in enumerate(t.rows):
            if j==0 or (len(t.rows)<5 and j<len(t.rows)-1):
                for cell in row.cells:
                    for p in cell.paragraphs:p.paragraph_format.keep_with_next=True
    d.save(dest)
if __name__=="__main__":build(*map(Path,sys.argv[1:3]))
