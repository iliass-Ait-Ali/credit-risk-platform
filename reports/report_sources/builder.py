"""Report renderer: turns the block list in content_*.py into a professional DOCX,
then drives Microsoft Word to refresh the table of contents and export a PDF.

Block DSL (one string per block):
  # Title            -> Heading 1 (a Part)
  ## Title           -> Heading 2 (a chapter)
  ### Title          -> Heading 3
  #### Title         -> Heading 4
  - bullet           -> bullet list item (leading "-- " gives a second level)
  1. numbered        -> numbered list item
  > callout          -> shaded callout paragraph
  | a | b |          -> inline table row (consecutive rows form one table; first row = header)
  [FIG path | caption]                  -> figure, auto-numbered
  [FIGW path | width_inches | caption]  -> figure with explicit width
  [TBL path.csv | caption | maxrows | col1,col2,...]  -> table from CSV, auto-numbered
  [EQ latex-ish text]                   -> centred equation paragraph
  [CODE] ... [/CODE]                    -> monospace block (multi-line inside one block)
  [PB]                                  -> page break
  [KV key :: value]                     -> definition-style line
  plain text                            -> body paragraph
Inline markup: **bold**, `code`, *italic*.
"""
import os
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
OUT_DOCX = ROOT / 'reports' / 'FINAL_PROJECT_REPORT.docx'
OUT_PDF = ROOT / 'reports' / 'FINAL_PROJECT_REPORT.pdf'

ACCENT = RGBColor(0x1F, 0x3B, 0x57)
ACCENT2 = RGBColor(0x2E, 0x86, 0xAB)
MUTED = RGBColor(0x55, 0x55, 0x55)
DANGER = RGBColor(0xB3, 0x38, 0x2C)

state = {'fig': 0, 'tbl': 0, 'figs': [], 'tbls': []}


# --------------------------------------------------------------------- helpers
def _el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn(k), v)
    return e


def add_field(paragraph, instr):
    r = paragraph.add_run()
    r._r.append(_el('w:fldChar', **{'w:fldCharType': 'begin'}))
    t = _el('w:instrText')
    t.set(qn('xml:space'), 'preserve')
    t.text = instr
    r._r.append(t)
    r._r.append(_el('w:fldChar', **{'w:fldCharType': 'separate'}))
    r._r.append(_el('w:fldChar', **{'w:fldCharType': 'end'}))


def shade(paragraph, fill):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.append(_el('w:shd', **{'w:val': 'clear', 'w:color': 'auto', 'w:fill': fill}))


def border(paragraph, side='left', color='2E86AB', sz='18'):
    pPr = paragraph._p.get_or_add_pPr()
    pbdr = _el('w:pBdr')
    pbdr.append(_el(f'w:{side}', **{'w:val': 'single', 'w:sz': sz, 'w:space': '6', 'w:color': color}))
    pPr.append(pbdr)


def keep_with_next(paragraph):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.append(_el('w:keepNext', **{'w:val': '1'}))


# a "|" that is not escaped as "\|" separates two table cells
CELL_SEP = re.compile(r'(?<!\\)\|')


def split_row(line):
    """Split a table-row block into cells, honouring backslash-escaped pipes."""
    parts = CELL_SEP.split(line.strip())
    if parts and not parts[0].strip():
        parts = parts[1:]
    if parts and not parts[-1].strip():
        parts = parts[:-1]
    return [c.strip().replace('\\|', '|') for c in parts]


INLINE = re.compile(r'(\*\*.+?\*\*|`.+?`|\*[^*]+?\*)')


def rich(paragraph, text, size=None, color=None):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith('**') and part.endswith('**'):
            r = paragraph.add_run(part[2:-2].replace('`', '')); r.bold = True
        elif part.startswith('`') and part.endswith('`'):
            r = paragraph.add_run(part[1:-1]); r.font.name = 'Consolas'; r.font.size = Pt((size or 10) - 1.5)
        elif part.startswith('*') and part.endswith('*') and len(part) > 2:
            r = paragraph.add_run(part[1:-1]); r.italic = True
        else:
            r = paragraph.add_run(part)
        if size:
            if not (part.startswith('`')):
                r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color
    return paragraph


# --------------------------------------------------------------------- styles
def setup(doc):
    st = doc.styles['Normal']
    st.font.name = 'Calibri'
    st.font.size = Pt(10)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.12
    st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for name, size, color, before, after in [
            ('Heading 1', 19, ACCENT, 20, 10), ('Heading 2', 14.5, ACCENT, 16, 7),
            ('Heading 3', 12, ACCENT2, 12, 5), ('Heading 4', 10.5, ACCENT2, 9, 4)]:
        h = doc.styles[name]
        h.font.name = 'Calibri'
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = color
        h.paragraph_format.space_before = Pt(before)
        h.paragraph_format.space_after = Pt(after)
        h.paragraph_format.keep_with_next = True
        h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    sec = doc.sections[0]
    sec.top_margin = Inches(0.85); sec.bottom_margin = Inches(0.85)
    sec.left_margin = Inches(0.9); sec.right_margin = Inches(0.9)
    sec.different_first_page_header_footer = True
    return doc


def add_footer(section, text):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text + '     |     page ')
    r.font.size = Pt(8); r.font.color.rgb = MUTED
    add_field(p, 'PAGE')
    r2 = p.add_run(' of ')
    r2.font.size = Pt(8); r2.font.color.rgb = MUTED
    add_field(p, 'NUMPAGES')
    for r in p.runs:
        r.font.size = Pt(8); r.font.color.rgb = MUTED


def add_header(section, text):
    p = section.header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p.add_run(text)
    r.font.size = Pt(8); r.font.color.rgb = MUTED
    r.italic = True


# --------------------------------------------------------------------- tables
def style_table(doc, table, header=True, fontsize=8, widths=None):
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = widths is None
    if widths is not None:
        tblPr = table._tbl.tblPr
        lay = _el('w:tblLayout', **{'w:type': 'fixed'})
        tblPr.append(lay)
    for i, row in enumerate(table.rows):
        for j, cell in enumerate(row.cells):
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(1.5)
                p.paragraph_format.space_before = Pt(1.5)
                p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.line_spacing = 1.0
                for r in p.runs:
                    r.font.size = Pt(fontsize)
                    if i == 0 and header:
                        r.bold = True
                        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            if i == 0 and header:
                tcPr = cell._tc.get_or_add_tcPr()
                tcPr.append(_el('w:shd', **{'w:val': 'clear', 'w:color': 'auto', 'w:fill': '1F3B57'}))
            elif i % 2 == 0:
                tcPr = cell._tc.get_or_add_tcPr()
                tcPr.append(_el('w:shd', **{'w:val': 'clear', 'w:color': 'auto', 'w:fill': 'F2F6FA'}))
    if header:
        trPr = table.rows[0]._tr.get_or_add_trPr()
        trPr.append(_el('w:tblHeader', **{'w:val': 'true'}))
    if widths:
        for row in table.rows:
            for j, w in enumerate(widths):
                if j < len(row.cells):
                    row.cells[j].width = Inches(w)


def caption(doc, kind, text):
    state[kind] += 1
    n = state[kind]
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(10)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    label = 'Figure' if kind == 'fig' else 'Table'
    r = p.add_run(f'{label} {n}. ')
    r.bold = True; r.font.size = Pt(8.5); r.font.color.rgb = ACCENT
    rich(p, text, size=8.5, color=MUTED)
    (state['figs'] if kind == 'fig' else state['tbls']).append((n, text))
    return n


# --------------------------------------------------------------------- render
def render(doc, blocks):
    pending_rows = []
    pending_break = [False]   # apply as page_break_before on the next element

    def brk(p):
        """Apply any pending page break to paragraph p (avoids empty break paragraphs,
        which can themselves overflow and create a blank page)."""
        if pending_break[0]:
            p.paragraph_format.page_break_before = True
            pending_break[0] = False
        return p

    def brk_before_table():
        if pending_break[0]:
            sp = doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(0)
            sp.paragraph_format.space_before = Pt(0)
            sp.paragraph_format.page_break_before = True
            pending_break[0] = False

    def flush_table():
        nonlocal pending_rows
        if not pending_rows:
            return
        ncol = max(len(r) for r in pending_rows)
        brk_before_table()
        t = doc.add_table(rows=0, cols=ncol)
        for r in pending_rows:
            cells = t.add_row().cells
            for j in range(ncol):
                txt = r[j] if j < len(r) else ''
                cells[j].text = ''
                rich(cells[j].paragraphs[0], txt)
        style_table(doc, t)
        pending_rows = []

    i = 0
    while i < len(blocks):
        b = blocks[i]
        i += 1
        if isinstance(b, str) and b.startswith('|') and b.count('|') >= 2:
            cells = split_row(b)
            if all(set(c) <= set('-: ') for c in cells) and pending_rows:
                continue
            pending_rows.append(cells)
            continue
        flush_table()
        if not isinstance(b, str) or not b.strip():
            continue
        s = b.rstrip()

        if s == '[PB]':
            pending_break[0] = True
            continue
        elif s.startswith('#### '):
            brk(doc.add_heading(s[5:], 4))
        elif s.startswith('### '):
            brk(doc.add_heading(s[4:], 3))
        elif s.startswith('## '):
            brk(doc.add_heading(s[3:], 2))
        elif s.startswith('# '):
            pending_break[0] = False
            h = doc.add_heading(s[2:], 1)
            h.paragraph_format.page_break_before = True
            pf = h.paragraph_format
            pf.space_before = Pt(4)
            pb = h._p.get_or_add_pPr()
            bd = _el('w:pBdr')
            bd.append(_el('w:bottom', **{'w:val': 'single', 'w:sz': '12', 'w:space': '6', 'w:color': '2E86AB'}))
            pb.append(bd)
        elif s.startswith('[FIGW '):
            path, wid, cap = [x.strip() for x in s[6:-1].split('|', 2)]
            p = brk(doc.add_paragraph()); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            p.add_run().add_picture(str(ROOT / path), width=Inches(float(wid)))
            keep_with_next(p)
            caption(doc, 'fig', cap)
        elif s.startswith('[FIG '):
            path, cap = [x.strip() for x in s[5:-1].split('|', 1)]
            p = brk(doc.add_paragraph()); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            p.add_run().add_picture(str(ROOT / path), width=Inches(6.5))
            keep_with_next(p)
            caption(doc, 'fig', cap)
        elif s.startswith('[TBL '):
            parts = [x.strip() for x in s[5:-1].split('|')]
            path, cap = parts[0], parts[1]
            maxrows = int(parts[2]) if len(parts) > 2 and parts[2] else 40
            cols = [c.strip() for c in parts[3].split(',')] if len(parts) > 3 and parts[3] else None
            df = pd.read_csv(ROOT / path)
            if cols:
                df = df[[c for c in cols if c in df.columns]]
            df = df.head(maxrows).fillna('')

            def fmt(v):
                txt = f'{v:.4f}' if isinstance(v, float) else str(v)
                return txt if len(txt) <= 118 else txt[:115].rstrip() + '…'

            cells_txt = [[fmt(v) for v in row] for row in df.itertuples(index=False)]
            hdr = [str(c) for c in df.columns]
            # proportional column widths, capped, summing to the text column width
            wmax = [max([len(h)] + [len(r[j]) for r in cells_txt]) for j, h in enumerate(hdr)]
            wmax = [min(w, 46) for w in wmax]
            tot = sum(wmax) or 1
            widths = [max(0.55, 6.5 * w / tot) for w in wmax]
            scale = 6.5 / sum(widths)
            widths = [w * scale for w in widths]
            brk_before_table()
            t = doc.add_table(rows=1, cols=len(hdr))
            for j, c in enumerate(hdr):
                t.rows[0].cells[j].text = c
            for row in cells_txt:
                cs = t.add_row().cells
                for j, v in enumerate(row):
                    cs[j].text = v
            style_table(doc, t, fontsize=7.2, widths=widths)
            caption(doc, 'tbl', cap)
        elif s.startswith('[CAPTBL '):
            cap = s[8:-1].strip()
            caption(doc, 'tbl', cap)
        elif s.startswith('[EQ '):
            p = brk(doc.add_paragraph()); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(8)
            r = p.add_run(s[4:-1])
            r.italic = True; r.font.size = Pt(11); r.font.name = 'Cambria Math'
            r.font.color.rgb = ACCENT
        elif s.startswith('[CODE]'):
            body = s[len('[CODE]'):].replace('[/CODE]', '').strip('\n')
            for ln in body.split('\n'):
                p = brk(doc.add_paragraph())
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.left_indent = Inches(0.18)
                p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
                shade(p, 'F4F5F7')
                r = p.add_run(ln if ln else ' ')
                r.font.name = 'Consolas'; r.font.size = Pt(8.4)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
        elif s.startswith('> '):
            p = brk(doc.add_paragraph())
            p.paragraph_format.left_indent = Inches(0.12)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(8)
            shade(p, 'EAF2F8')
            border(p, 'left', '2E86AB', '24')
            rich(p, s[2:], size=9.5)
        elif s.startswith('! '):
            p = brk(doc.add_paragraph())
            p.paragraph_format.left_indent = Inches(0.12)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(8)
            shade(p, 'FBEDEB')
            border(p, 'left', 'B3382C', '24')
            rich(p, s[2:], size=9.5)
        elif s.startswith('[KV '):
            k, v = s[4:-1].split('::', 1)
            p = brk(doc.add_paragraph())
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(k.strip() + '  ')
            r.bold = True; r.font.color.rgb = ACCENT
            rich(p, v.strip())
        elif s.startswith('-- '):
            p = brk(doc.add_paragraph(style='List Bullet 2'))
            p.paragraph_format.space_after = Pt(2)
            rich(p, s[3:])
        elif s.startswith('- '):
            p = brk(doc.add_paragraph(style='List Bullet'))
            p.paragraph_format.space_after = Pt(2)
            rich(p, s[2:])
        elif re.match(r'^\d+\.\s', s):
            p = brk(doc.add_paragraph())
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.left_indent = Inches(0.30)
            p.paragraph_format.first_line_indent = Inches(-0.30)
            num = re.match(r'^(\d+)\.\s', s).group(1)
            r = p.add_run(f'{num}.	'); r.bold = True; r.font.color.rgb = ACCENT
            rich(p, re.sub(r'^\d+\.\s', '', s))
        else:
            p = brk(doc.add_paragraph())
            rich(p, s)
    flush_table()


# --------------------------------------------------------------------- front matter
def title_page(doc, meta):
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(meta['eyebrow']); r.font.size = Pt(11); r.font.color.rgb = ACCENT2
    r.bold = True
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(meta['title'])
    r.font.size = Pt(28); r.bold = True; r.font.color.rgb = ACCENT
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(meta['subtitle'])
    r.font.size = Pt(13); r.font.color.rgb = MUTED; r.italic = True
    doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(ROOT / 'reports/figures_new/F05_roc_pr_all_models.png'), width=Inches(5.6))
    doc.add_paragraph()
    t = doc.add_table(rows=0, cols=2)
    for k, v in meta['facts']:
        c = t.add_row().cells
        c[0].text = k; c[1].text = v
    style_table(doc, t, header=False, fontsize=9, widths=[2.1, 4.2])
    for row in t.rows:
        for r in row.cells[0].paragraphs[0].runs:
            r.bold = True; r.font.color.rgb = ACCENT
    doc.add_page_break()


def toc_page(doc):
    doc.add_heading('Table of Contents', 1)
    p = doc.add_paragraph()
    add_field(p, r'TOC \o "1-3" \h \z \u')
    doc.add_paragraph()
    doc.add_page_break()


def list_of(doc, kind, title):
    doc.add_heading(title, 1)
    items = state['figs'] if kind == 'fig' else state['tbls']
    label = 'Figure' if kind == 'fig' else 'Table'
    t = doc.add_table(rows=0, cols=2)
    for n, cap in items:
        c = t.add_row().cells
        c[0].text = f'{label} {n}'
        c[1].text = re.sub(r'\*\*|`|(?<!\w)\*(?!\w)', '', cap)
    style_table(doc, t, header=False, fontsize=8.5, widths=[0.9, 5.6])
    for row in t.rows:
        for r in row.cells[0].paragraphs[0].runs:
            r.bold = True; r.font.color.rgb = ACCENT


# --------------------------------------------------------------------- pdf
def to_pdf():
    import win32com.client
    word = win32com.client.DispatchEx('Word.Application')
    word.Visible = False
    try:
        d = word.Documents.Open(str(OUT_DOCX))
        # refresh TOC and every field so page numbers resolve
        for toc in d.TablesOfContents:
            toc.Update()
        d.Fields.Update()
        for sec in d.Sections:
            for hf in list(sec.Footers) + list(sec.Headers):
                hf.Range.Fields.Update()
        d.Repaginate()
        d.SaveAs2(str(OUT_DOCX))
        d.ExportAsFixedFormat(str(OUT_PDF), 17, False, 0, 0, 0, 0, 0, True, True, 0, True, True, False)
        pages = d.ComputeStatistics(2)
        d.Close(False)
        return pages
    finally:
        word.Quit()
