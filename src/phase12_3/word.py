"""Turn the Phase 12.3 report data into a formatted Word document."""
import json
from pathlib import Path
import sys


def field(paragraph, code, default=""):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    run = paragraph.add_run()
    for kind in ("begin","instrText","separate","default","end"):
        if kind in ("instrText","default"):
            element = OxmlElement("w:instrText" if kind == "instrText" else "w:t")
            element.text = f" {code} " if kind == "instrText" else default
            element.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        else:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        run._r.append(element)


def docx(path,title,subtitle,refs,abstract,sections):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_TAB_ALIGNMENT,WD_TAB_LEADER
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm,Pt,RGBColor
    from PIL import Image

    document=Document()
    document.core_properties.title=title+"——"+subtitle
    document.core_properties.author="Wheelie Robot RL"
    page=document.sections[0]
    page.page_width,page.page_height=Cm(21),Cm(29.7)
    page.left_margin,page.right_margin=Cm(2.0),Cm(2.0)
    page.top_margin,page.bottom_margin=Cm(1.95),Cm(1.75)
    page.different_first_page_header_footer=True
    for name,size,color,east in (("Title",25,"000000","微软雅黑"),("Subtitle",13,"4d697d","微软雅黑"),
            ("Normal",10.5,"243545","宋体"),("Heading 1",17,"173550","微软雅黑"),
            ("Caption",9.0,"4d6575","微软雅黑"),("Header",8.6,"50677b","微软雅黑"),("Footer",8.6,"50677b","微软雅黑")):
        style=document.styles[name]
        style.font.name="Aptos"
        style.font.color.rgb=RGBColor.from_string(color)
        style.font.size=Pt(size)
        style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"),east)
    for item in document.styles["Title"].element.get_or_add_pPr().findall(qn("w:pBdr")):
        item.getparent().remove(item)
    document.styles["Subtitle"].font.italic=False
    document.styles["Normal"].paragraph_format.line_spacing=1.25
    document.styles["Normal"].paragraph_format.space_after=Pt(7)
    document.styles["Caption"].paragraph_format.keep_with_next=True
    page.header.paragraphs[0].text="WHEELIE ROBOT RL      /      PHASE 12.3                        纯 PPO 双轮动态平衡"
    footer=page.footer.paragraphs[0]
    footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("Wheelie Robot RL     /     ")
    field(footer,"PAGE","1")
    document.add_paragraph("科研技术报告    /    PHASE 12.3","Subtitle").paragraph_format.space_before=Pt(85)
    document.add_paragraph("基于学习型执行器的\n四轮机器人动态平衡控制研究","Title")
    document.add_paragraph(subtitle,"Subtitle")
    document.add_paragraph("Wheelie Robot RL\n2026 年 11 月 26 日").paragraph_format.space_before=Pt(95)
    document.add_page_break()
    document.add_heading("摘要",1)
    document.add_paragraph(abstract)
    document.add_paragraph("关键词　双轮平衡、纯 PPO、执行器辨识、历史观测、域随机化、模型间迁移。")
    references={"title":"参考文献","paragraphs":[f"[{i}] {s}" for i,s in enumerate(refs,1)],"figures":[],"tables":[]}
    all_sections=[*sections,references]
    document.add_heading("目录",1)
    for i,s in enumerate(all_sections,1):
        para=document.add_paragraph()
        para.paragraph_format.space_after=Pt(3)
        para.paragraph_format.tab_stops.add_tab_stop(Cm(16.7),WD_TAB_ALIGNMENT.RIGHT,WD_TAB_LEADER.DOTS)
        para.add_run(s["title"]+"\t")
        field(para,f"PAGEREF chapter{i}","更新页码")
    ni=nt=0
    for i,s in enumerate(all_sections,1):
        heading=document.add_heading(s["title"],1)
        if i==1 or s["title"].startswith(("第 6 章","第 9 章","第 11 章","第 13 章")):
            heading.paragraph_format.page_break_before=True
        start,end=OxmlElement("w:bookmarkStart"),OxmlElement("w:bookmarkEnd")
        start.set(qn("w:id"),str(i))
        start.set(qn("w:name"),f"chapter{i}")
        end.set(qn("w:id"),str(i))
        heading._p.insert(1,start)
        heading._p.append(end)
        heading.paragraph_format.space_before=Pt(15)
        heading.paragraph_format.space_after=Pt(8)
        for paragraph in s["paragraphs"]:
            pp=document.add_paragraph(paragraph)
            pp.paragraph_format.first_line_indent=Cm(.68) if i<len(all_sections) else Cm(0)
        for name,head,rows in s["tables"]:
            if not rows:continue
            nt+=1
            document.add_paragraph(f"表 {nt}　{name}","Caption")
            t=document.add_table(rows=0,cols=len(head))
            t.style="Light Shading Accent 1"
            for a,x in enumerate([head,*rows]):
                row=t.add_row()
                if a==0:
                    header=OxmlElement("w:tblHeader")
                    row._tr.get_or_add_trPr().append(header)
                no_split=OxmlElement("w:cantSplit")
                row._tr.get_or_add_trPr().append(no_split)
                for cell,v in zip(row.cells,x):
                    cell.text=str(v)
                    pp=cell.paragraphs[0]
                    pp.paragraph_format.space_after=Pt(1)
                    for run in pp.runs:
                        run.font.size=Pt(8.2)
                        run.bold=a==0
        valid=[(f,title,explain) for f,title,explain in s["figures"] if Path(f).exists()]
        for f,title,explain in valid:
            ni+=1
            p=document.add_paragraph()
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next=True
            p.paragraph_format.space_before=Pt(5)
            p.paragraph_format.space_after=Pt(2)
            with Image.open(f) as im:
                max_height=6.6 if len(valid)>1 else 9.2
                w=min(16.0,im.width/im.height*max_height)
            shape=p.add_run().add_picture(str(f),width=Cm(w))
            shape._inline.docPr.set("descr",title)
            p=document.add_paragraph(f"图 {ni}　{title}","Caption")
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            document.add_paragraph(explain)
    update=OxmlElement("w:updateFields")
    update.set(qn("w:val"),"true")
    document.settings.element.append(update)
    document.save(path)
    assert len(Document(path).inline_shapes)==ni
    print(f"Word report generated with {ni} embedded figures",flush=True)


if __name__=="__main__":
    data=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    docx(Path(sys.argv[2]),**data)
