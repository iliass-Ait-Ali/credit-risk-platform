"""Assemble the final report: DOCX via python-docx, then PDF via Microsoft Word COM."""
import sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]
import os
os.chdir(ROOT)

import builder as B
import content_a, content_b, content_c, content_d, content_e, content_f, content_g
from docx import Document

BLOCKS = (content_a.BLOCKS + content_b.BLOCKS + content_c.BLOCKS + content_d.BLOCKS
          + content_e.BLOCKS + content_f.BLOCKS + content_g.BLOCKS)

print(f'{len(BLOCKS)} content blocks')

doc = Document()
B.setup(doc)
sec = doc.sections[0]
B.add_footer(sec, 'Credit Default Risk Prediction — Reverse-Engineering and Technical Audit')
B.add_header(sec, 'Reverse-Engineering and Technical Audit  ·  August 2026')

B.title_page(doc, content_a.META)
B.toc_page(doc)
B.render(doc, BLOCKS)

# lists of figures and tables, appended at the end where the counters are final
doc.add_page_break()
B.list_of(doc, 'fig', 'List of Figures')
doc.add_page_break()
B.list_of(doc, 'tbl', 'List of Tables')

doc.save(B.OUT_DOCX)
print(f'wrote {B.OUT_DOCX}  ({B.OUT_DOCX.stat().st_size/1024**2:.1f} MB)')
print(f'  figures: {B.state["fig"]}   tables: {B.state["tbl"]}')

t0 = time.time()
try:
    pages = B.to_pdf()
    print(f'wrote {B.OUT_PDF}  ({B.OUT_PDF.stat().st_size/1024**2:.1f} MB)  '
          f'{pages} pages  in {time.time()-t0:.0f}s')
except Exception as e:
    print(f'PDF export failed: {type(e).__name__}: {e}')
    raise
