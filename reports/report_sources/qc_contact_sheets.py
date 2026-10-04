"""Render the whole PDF as contact sheets so every page can be visually inspected.
12 pages per sheet in a 4x3 grid, page numbers burned in."""
from pathlib import Path
import fitz
from PIL import Image, ImageDraw

PDF = Path('reports/FINAL_PROJECT_REPORT.pdf')
OUT = Path('reports/logs/qc_contact'); OUT.mkdir(parents=True, exist_ok=True)
for f in OUT.glob('*.png'):
    f.unlink()

doc = fitz.open(PDF)
COLS, ROWS = 4, 3
PER = COLS * ROWS
DPI = 62                     # ~510 px wide per page
GAP, LABEL = 10, 16

sheets = 0
for start in range(0, len(doc), PER):
    pages = list(range(start, min(start + PER, len(doc))))
    pix0 = doc[pages[0]].get_pixmap(dpi=DPI)
    w, h = pix0.width, pix0.height
    sheet = Image.new('RGB', (COLS * w + (COLS + 1) * GAP,
                              ROWS * (h + LABEL) + (ROWS + 1) * GAP), '#8a8f98')
    d = ImageDraw.Draw(sheet)
    for i, pno in enumerate(pages):
        pix = doc[pno].get_pixmap(dpi=DPI)
        img = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
        c, r = i % COLS, i // COLS
        x = GAP + c * (w + GAP)
        y = GAP + r * (h + LABEL + GAP)
        sheet.paste(img, (x, y))
        d.rectangle([x - 1, y - 1, x + w, y + h], outline='#333')
        d.text((x + 3, y + h + 3), f'page {pno + 1}', fill='white')
    name = f'sheet_{sheets + 1:02d}_p{pages[0] + 1:03d}-{pages[-1] + 1:03d}.png'
    sheet.save(OUT / name)
    print('wrote', name)
    sheets += 1
print(f'\n{sheets} contact sheets covering all {len(doc)} pages -> {OUT}')
