"""Format A4 manuscript with a linked chapter index and embedded research figures."""
from datetime import datetime
import json
from pathlib import Path
import sys

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, RGBColor

from ..phase12_3.word import docx


def style_table(table):
    properties=table._tbl.tblPr
    borders=OxmlElement("w:tblBorders")
    for side in ("top","left","bottom","right","insideH","insideV"):
        edge=OxmlElement(f"w:{side}")
        for key,value in (("val","single"),("sz","4"),("color","D9D9D9")):
            edge.set(qn(f"w:{key}"),value)
        borders.append(edge)
    properties.insert_element_before(borders,"w:tblShd","w:tblLayout","w:tblCellMar","w:tblLook")
    for i,row in enumerate(table.rows):
        fill="22435F" if i==0 else "F1F5F8" if i%2==0 else "FFFFFF"
        for j,cell in enumerate(row.cells):
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            shading=OxmlElement("w:shd")
            shading.set(qn("w:fill"),fill)
            cell._tc.get_or_add_tcPr().append(shading)
            for line in cell.paragraphs:
                if i==0:
                    line.paragraph_format.keep_with_next=True
                    for run in line.runs:
                        run.font.color.rgb=RGBColor.from_string("FFFFFF")
                elif j and cell.text.strip().replace(".","").replace("-","").replace("/","").isdigit():
                    line.alignment=WD_ALIGN_PARAGRAPH.CENTER


def build(source,dest):
    data=json.loads(source.read_text(encoding="utf8"))
    docx(dest,**data)
    d=Document(dest)
    for name,color in (("Title","173550"),("Heading 1","173550"),("Subtitle","3F607D"),("Header","50677B")):
        d.styles[name].font.color.rgb=RGBColor.from_string(color)
    d.paragraphs[0].text="科研技术报告    /    PHASE 12.4.4"
    d.paragraphs[3].text="Wheelie Robot RL\n"+datetime.now().strftime("%Y 年 %m 月 %d 日")
    d.sections[0].header.paragraphs[0].text="WHEELIE ROBOT RL    /    PHASE 12.4.4              双轮零速稳定和动态制动"
    for p in d.paragraphs:
        if p.text.startswith("关键词"):
            p.text="关键词　双轮平衡、零速度、动态制动、因果速度估计、执行器死区、模型迁移。"
        if p.style.name=="Heading 1" and p.text.startswith(("第 ","附录")):
            p.paragraph_format.page_break_before=not p.text.startswith(("第 2 章","第 3 章"))
        for instruction in p._p.xpath(".//w:instrText"):
            if instruction.text.strip().startswith("PAGEREF"):
                instruction.text=instruction.text.rstrip()+r" \h "
        if p.text.startswith("FORMULA "):
            number,expression=p.text.removeprefix("FORMULA ").split(" ",1)
            p.clear()
            p.paragraph_format.first_line_indent=Cm(0)
            p.paragraph_format.keep_together=True
            stops=p.paragraph_format.tab_stops
            stops.add_tab_stop(Cm(8.5),WD_TAB_ALIGNMENT.CENTER)
            stops.add_tab_stop(Cm(16.7),WD_TAB_ALIGNMENT.RIGHT)
            p.add_run("\t")
            equation=p.add_run(expression)
            equation.font.name="Cambria Math"
            p.add_run(f"\t({number})")
    for t in d.tables:
        style_table(t)
    d.save(dest)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:3]))
