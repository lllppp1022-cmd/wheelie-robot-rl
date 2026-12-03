"""Typeset the Chinese report with the bundled document runtime."""
import json
from pathlib import Path
import sys
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from ..phase12_3.word import docx

def build(source,dest):
    data=json.loads(source.read_text(encoding="utf8"))
    docx(dest,**data)
    d=Document(dest)
    d.paragraphs[0].text="科研技术报告　/　PHASE 12.7"
    d.paragraphs[1].text=data["title"]
    d.paragraphs[3].text="Wheelie Robot RL　/　强化学习与接触动力学"
    d.sections[0].header.paragraphs[0].text="WHEELIE ROBOT RL　 /　 PHASE 12.7　　复杂地形多技能动态控制"
    for p in d.paragraphs:
        if p.text.startswith("关键词"):p.text="关键词　连续速度控制、复杂地形、纯 PPO、接触冲量、空间动力学"
        if p.style.name=="Heading 1" and p.text.startswith("第 "):
            p.paragraph_format.page_break_before=True
    # Replace the manual chapter index with a field that Word can regenerate.
    header=next(p for p in d.paragraphs if p.text.strip()=="目录")
    paragraph=header._p.getnext()
    while paragraph is not None and paragraph.xpath(".//w:instrText[contains(text(),'PAGEREF')]"):
        nxt=paragraph.getnext();paragraph.getparent().remove(paragraph);paragraph=nxt
    item=OxmlElement("w:p");header._p.addnext(item)
    field=OxmlElement("w:fldSimple");field.set(qn("w:instr"),'TOC \\o "1-1" \\h \\z \\u');item.append(field)
    d.save(dest)
if __name__=="__main__":build(*map(Path,sys.argv[1:3]))
