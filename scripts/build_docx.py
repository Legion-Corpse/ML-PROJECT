"""Build a submission .docx from one of the Markdown documents in docs/.

    python scripts/build_docx.py docs/methodology_document.md "Methodology"
    python scripts/build_docx.py docs/results_document.md "Results, Discussion and Inference"

pandoc (via pypandoc_binary) converts Markdown + LaTeX math to docx with native OMML equations;
python-docx then styles the reference document and post-processes tables and the code block. The
Markdown starts with the title line, a bold subtitle line and the author line, which are replaced by
the title block and a borderless author table.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pypandoc
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/methodology_document.md")
SUBTITLE = sys.argv[2] if len(sys.argv) > 2 else "Methodology"
OUT = SRC.with_suffix(".docx")
WORK = Path(tempfile.mkdtemp())
REF = WORK / "reference.docx"
TMP_MD = WORK / "for_pandoc.md"

FONT = "Times New Roman"
MONO = "Courier New"
M_T = "{http://schemas.openxmlformats.org/officeDocument/2006/math}t"
M_OMATH = "{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath"


def set_font(style, name=FONT, size=None, bold=None, italic=None, color=RGBColor(0, 0, 0)):
    f = style.font
    f.name = name
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), name)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]
    if size is not None:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color is not None:
        f.color.rgb = color


def build_reference():
    subprocess.run(
        [pypandoc.get_pandoc_path(), "-o", str(REF), "--print-default-data-file", "reference.docx"],
        check=True,
    )
    doc = Document(str(REF))
    st = doc.styles
    for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Block Text"):
        if name in [s.name for s in st]:
            s = st[name]
            set_font(s, size=11)
            pf = s.paragraph_format
            pf.space_after = Pt(6)
            pf.line_spacing = 1.15
            if name in ("Body Text", "First Paragraph"):
                pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    st["Compact"].paragraph_format.space_after = Pt(2)
    set_font(st["Title"], size=16, bold=True)
    st["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    st["Title"].paragraph_format.space_after = Pt(6)
    set_font(st["Subtitle"], size=13, bold=False, italic=False)
    st["Subtitle"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(st["Author"], size=11, italic=True)
    st["Author"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for lvl, size in ((1, 14), (2, 12), (3, 11)):
        s = st[f"Heading {lvl}"]
        set_font(s, size=size, bold=True, italic=False)
        s.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.keep_with_next = True
    if "Image Caption" in [x.name for x in st]:
        set_font(st["Image Caption"], size=10, italic=True)
        st["Image Caption"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        st["Image Caption"].paragraph_format.space_after = Pt(10)
    for name in ("Captioned Figure", "Figure"):
        if name in [x.name for x in st]:
            st[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            st[name].paragraph_format.keep_with_next = True
            st[name].paragraph_format.space_before = Pt(6)
    for name in ("Source Code", "Verbatim Char"):
        if name in [s.name for s in st]:
            set_font(st[name], name=MONO, size=8.5)
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.54))
    doc.save(str(REF))


def prepare_markdown():
    text = SRC.read_text()
    lines = text.splitlines()
    assert lines[0].startswith("# ")
    title = lines[0][2:].strip()
    main, sub = title.split(": ", 1)
    # Drop title, the bold "Methodology" line and the author line; pandoc renders them from YAML.
    body = "\n".join(lines[1:])
    body = body.replace(f"**{SUBTITLE}**\n", "", 1)
    body = re.sub(r"^Sankalp Arya \(240905578\).*\n", "", body, count=1, flags=re.M)  # authors: table below
    body = re.sub(r"^---\s*$", "", body, flags=re.M)  # horizontal rules
    yaml = (
        "---\n"
        f'title: "{main}: {sub}"\n'
        f'subtitle: "{SUBTITLE}"\n'
        "---\n"
    )
    TMP_MD.write_text(yaml + body)


def set_cell_borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(borders)


def shade(cell, fill="E7E6E6"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def set_widths(table, text_width_cm=15.92):
    ncols = len(table.columns)
    lens = [0.0] * ncols
    for row in table.rows:
        for j, cell in enumerate(row.cells[:ncols]):
            txt = "".join(t.text or "" for t in cell._tc.iter() if t.tag in (qn("w:t"), M_T))
            lens[j] = max(lens[j], min(len(txt), 70))
    has_math = [any(c._tc.find('.//' + M_OMATH) is not None for c in col.cells) for col in table.columns]
    weights = [max(l, 6) ** 0.8 for l in lens]
    tot = sum(weights)
    widths = [max(text_width_cm * w / tot, 3.0 if m else 2.1) for w, m in zip(weights, has_math)]
    scale = text_width_cm / sum(widths)
    widths = [w * scale for w in widths]
    tblPr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:type"), "dxa")
    tblW.set(qn("w:w"), str(int(text_width_cm / 2.54 * 1440)))
    grid = table._tbl.tblGrid
    for j, gc in enumerate(grid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths[j] / 2.54 * 1440)))
    for row in table.rows:
        for j, cell in enumerate(row.cells[:ncols]):
            cell.width = Cm(widths[j])


AUTHORS = [("Sankalp Arya", "240905578"), ("Aditya Chetan Thakar", "240905588"),
           ("Abhyuday Gupta", "240905576"), ("Shaurya Jain", "240905598")]


def add_author_table(doc):
    """Borderless 2 x 2 author block (name in italics, registration number below) after the subtitle."""
    sub = next(p for p in doc.paragraphs if p.style.name == "Subtitle")
    table = doc.add_table(rows=2, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for k, (name, reg) in enumerate(AUTHORS):
        cell = table.cell(k // 2, k % 2)
        cell.width = Cm(7.0)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(name)
        r.italic = True
        r.font.size = Pt(11)
        r.font.name = FONT
        p2 = cell.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.space_after = Pt(8)
        r2 = p2.add_run(reg)
        r2.font.size = Pt(11)
        r2.font.name = FONT
    # Borderless: no table style, every border "nil", no header-row conditional formatting (Word draws a
    # rule under the first row of the default "Table" style even when LibreOffice does not).
    tblPr = table._tbl.tblPr
    for tag in ("w:tblStyle", "w:tblBorders", "w:tblLook"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)
    look = OxmlElement("w:tblLook")
    for attr, val in (("w:val", "0000"), ("w:firstRow", "0"), ("w:lastRow", "0"), ("w:firstColumn", "0"),
                      ("w:lastColumn", "0"), ("w:noHBand", "1"), ("w:noVBand", "1")):
        look.set(qn(attr), val)
    tblPr.append(look)
    for row in table.rows:
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tcb = OxmlElement("w:tcBorders")
            for edge in ("top", "left", "bottom", "right"):
                el = OxmlElement(f"w:{edge}")
                el.set(qn("w:val"), "nil")
                tcb.append(el)
            tcPr.append(tcb)
    sub._p.addnext(table._tbl)
    spacer = OxmlElement("w:p")
    table._tbl.addnext(spacer)


def postprocess():
    doc = Document(str(OUT))
    for table in doc.tables:
        prev = table._tbl.getprevious()  # keep a table's lead-in line on the same page as the table
        prev_text = "".join(t.text or "" for t in prev.iter(qn("w:t"))) if prev is not None else ""
        if prev is not None and prev.tag == qn("w:p") and len(prev_text) < 120:  # short lead-ins only
            ppr = prev.get_or_add_pPr()
            kwn = OxmlElement("w:keepNext")
            ppr.append(kwn)
        for t in table._tbl.iter(qn("w:t")):  # allow line breaks inside long identifiers
            if t.text and ("_" in t.text or "/" in t.text):
                t.text = t.text.replace("_", "_\u200b").replace("/", "/\u200b")
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_cell_borders(table)
        set_widths(table)
        for i, row in enumerate(table.rows):
            trPr = row._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit")  # keep each row on one page
            cs.set(qn("w:val"), "true")
            trPr.append(cs)
            # Repeat header row across pages.
            if i == 0:
                trPr = row._tr.get_or_add_trPr()
                h = OxmlElement("w:tblHeader")
                h.set(qn("w:val"), "true")
                trPr.append(h)
            for cell in row.cells:
                if i == 0:
                    shade(cell)
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    p.paragraph_format.space_after = Pt(1)
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.line_spacing = 1.0
                    for r in p.runs:
                        r.font.size = Pt(9.5)
                        if i == 0:
                            r.font.bold = True
                        if r.style is not None and r.style.name == "Verbatim Char":
                            # identifiers in tables: body font so they wrap at sensible points
                            r.style = None
                            r.font.name = FONT
                            r.font.size = Pt(9)
    for p in doc.paragraphs:
        if p.style.name == "Source Code":
            p.paragraph_format.keep_together = True
            p.paragraph_format.line_spacing = 1.0
            for r in p.runs:
                r.font.size = Pt(8.5)
        # References: hanging indent.
        if re.match(r"^\[\d+\] ", p.text):
            p.paragraph_format.left_indent = Cm(0.9)
            p.paragraph_format.first_line_indent = Cm(-0.9)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(3)
            for r in p.runs:
                r.font.size = Pt(10)
    doc.core_properties.title = f"Hidden-State Cascade Stability Under Query Distribution Shift: {SUBTITLE}"
    add_author_table(doc)
    doc.core_properties.author = "Sankalp Arya; Aditya Chetan Thakar; Abhyuday Gupta; Shaurya Jain"
    doc.save(str(OUT))


def main():
    build_reference()
    prepare_markdown()
    pypandoc.convert_file(
        str(TMP_MD),
        "docx",
        format="markdown+tex_math_dollars+pipe_tables",
        outputfile=str(OUT),
        extra_args=[f"--reference-doc={REF}", "--columns=60", f"--resource-path={SRC.parent}"],
    )
    postprocess()
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
