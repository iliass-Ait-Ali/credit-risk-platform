"""Quality-control pass over the rendered PDF: detect blank pages, overflow past the
right margin, orphaned headings, oversized images and page-count statistics.
Also renders contact sheets so pages can be inspected visually."""
import sys
from pathlib import Path
import fitz

PDF = Path('reports/FINAL_PROJECT_REPORT.pdf')
OUT = Path('reports/logs/qc_pages'); OUT.mkdir(parents=True, exist_ok=True)
doc = fitz.open(PDF)
W, H = doc[0].rect.width, doc[0].rect.height
print(f'{len(doc)} pages, {W:.0f} x {H:.0f} pt')

LEFT, RIGHT = 0.9 * 72, W - 0.9 * 72
TOP, BOTTOM = 0.85 * 72, H - 0.85 * 72
issues = []
blanks, overflow, tiny = [], [], []
for i, page in enumerate(doc, 1):
    txt = page.get_text().strip()
    blocks = page.get_text('blocks')
    imgs = page.get_images(full=True)
    if len(txt) < 40 and not imgs:
        blanks.append(i)
    # anything drawn beyond the right margin
    for b in blocks:
        x0, y0, x1, y1 = b[:4]
        if x1 > RIGHT + 4:
            overflow.append((i, round(x1 - RIGHT, 1), b[4][:60].replace('\n', ' ')))
            break
    for b in page.get_drawings():
        r = b['rect']
        if r.x1 > RIGHT + 6:
            overflow.append((i, round(r.x1 - RIGHT, 1), '<drawing>'))
            break
    # image widths
    for im in page.get_images(full=True):
        try:
            rects = page.get_image_rects(im[0])
        except Exception:
            continue
        for r in rects:
            if r.width > (RIGHT - LEFT) + 6:
                issues.append(f'p{i}: image wider than the text column ({r.width:.0f} pt)')
            if r.height > (BOTTOM - TOP) + 6:
                issues.append(f'p{i}: image taller than the text block ({r.height:.0f} pt)')

print(f'\nblank pages: {blanks if blanks else "none"}')
seen = set()
ov = [o for o in overflow if not (o[0] in seen or seen.add(o[0]))]
print(f'pages with content past the right margin: {len(ov)}')
for p, d, t in ov[:25]:
    print(f'   p{p:>4}  +{d:>5} pt  {t}')
for it in issues[:25]:
    print('  ', it)

# orphaned headings: a heading-sized line within 60 pt of the page bottom
orphans = []
for i, page in enumerate(doc, 1):
    for blk in page.get_text('dict')['blocks']:
        if blk.get('type') != 0:
            continue
        for ln in blk['lines']:
            for sp in ln['spans']:
                if sp['size'] >= 12 and sp['bbox'][3] > BOTTOM - 55 and len(sp['text'].strip()) > 4:
                    orphans.append((i, round(sp['size'], 1), sp['text'][:50]))
print(f'\npotential orphaned headings near a page bottom: {len(orphans)}')
for o in orphans[:20]:
    print('   p%-4d size %.1f  %s' % o)

# very short pages (possible bad breaks)
short = [(i, len(p.get_text().strip())) for i, p in enumerate(doc, 1)
         if 40 <= len(p.get_text().strip()) < 320 and not p.get_images()]
print(f'\nvery sparse text pages (no image, <320 chars): {len(short)}')
for s in short[:20]:
    print('   p%-4d %d chars' % s)

# contact sheets
sel = sys.argv[1:] or []
if sel:
    for spec in sel:
        a, b = (int(x) for x in spec.split('-')) if '-' in spec else (int(spec), int(spec))
        for n in range(a, b + 1):
            pix = doc[n - 1].get_pixmap(dpi=110)
            pix.save(OUT / f'page_{n:03d}.png')
    print(f'\nrendered pages {sel} to {OUT}')
