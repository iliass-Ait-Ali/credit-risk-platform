"""Audit 11 - file-by-file technical inventory, code inventory, and a search for any
web/API/dashboard/database/test code anywhere in the repository."""
import ast, hashlib, json, os, re
import pandas as pd
from pathlib import Path

TAB = Path('reports/tables'); EV = Path('reports/evidence')
SKIP_DIRS = {'.git', '__pycache__', '.venv', 'venv', 'node_modules'}
AUDIT_DIRS = {'evidence', 'tables', 'diagrams', 'figures_new', 'logs', 'report_sources'}


def md5(p, limit=None):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


rows = []
for root, dirs, files in os.walk('.'):
    dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
    norm = Path(root).as_posix().lstrip('./')
    added_by_audit = any(norm == f'reports/{d}' or norm.startswith(f'reports/{d}/') for d in AUDIT_DIRS)
    for fn in sorted(files):
        p = Path(root) / fn
        try:
            st = p.stat()
        except OSError:
            continue
        big = st.st_size > 60 * 1024 * 1024
        rows.append({
            'path': str(p).replace('\\', '/').lstrip('./'),
            'ext': p.suffix.lower(),
            'size_bytes': st.st_size,
            'size_human': (f'{st.st_size/1024**3:.2f} GB' if st.st_size > 1024**3
                           else f'{st.st_size/1024**2:.1f} MB' if st.st_size > 1024**2
                           else f'{st.st_size/1024:.1f} KB'),
            'mtime': pd.Timestamp(st.st_mtime, unit='s').strftime('%Y-%m-%d %H:%M'),
            'md5': '(skipped, >60MB)' if big else md5(p),
            'origin': 'ADDED BY THIS AUDIT' if added_by_audit else 'original project',
        })
inv = pd.DataFrame(rows).sort_values(['origin', 'path'])
inv.to_csv(TAB / 'file_inventory.csv', index=False)
orig = inv[inv.origin == 'original project']
print(f'{len(inv)} files total; {len(orig)} belong to the original project, '
      f'{len(inv)-len(orig)} were added by this audit')
print(f'original project size: {orig.size_bytes.sum()/1024**3:.2f} GB')
print('\nby extension (original project only):')
ext = orig.groupby('ext').agg(files=('path', 'size'), bytes=('size_bytes', 'sum')).sort_values('bytes', ascending=False)
ext['MB'] = (ext.bytes / 1024**2).round(1)
print(ext[['files', 'MB']].to_string())
ext.to_csv(TAB / 'file_inventory_by_extension.csv')

# ------------------------------------------------------ python code inventory
code_rows = []
for f in sorted(list(Path('src').glob('*.py')) + [Path('config.py'), Path('examples.py')]):
    src = f.read_text(encoding='utf-8')
    tree = ast.parse(src)
    loc = len(src.splitlines())
    blank = sum(1 for l in src.splitlines() if not l.strip())
    comment = sum(1 for l in src.splitlines() if l.strip().startswith('#'))
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    docstrings = sum(1 for n in classes + funcs if ast.get_docstring(n))
    code_rows.append({
        'file': str(f).replace('\\', '/'), 'total_lines': loc, 'blank': blank, 'comment_lines': comment,
        'classes': len(classes), 'functions_methods': len(funcs),
        'documented': f'{docstrings}/{len(classes)+len(funcs)}',
        'class_names': ', '.join(c.name for c in classes),
        'has_main_guard': "__main__" in src,
        'prints_emoji': bool(re.search(r'[✀-➿☀-⛿\U0001F300-\U0001FAFF✅❌⚠]', src)),
    })
code = pd.DataFrame(code_rows)
code.to_csv(TAB / 'python_code_inventory.csv', index=False)
print('\nPython code inventory:')
print(code[['file', 'total_lines', 'classes', 'functions_methods', 'documented', 'prints_emoji']].to_string(index=False))
print(f'\nTotal Python lines outside notebooks: {code.total_lines.sum()}')
print(f'Every module documented: {all("/" not in d or d.split("/")[0] == d.split("/")[1] for d in code.documented)}')

# ------------------------------------------------------ search for app/API/db/test code
patterns = {
    'Flask': r'\bfrom flask\b|\bimport flask\b',
    'FastAPI': r'\bfastapi\b',
    'Django': r'\bdjango\b',
    'Streamlit': r'\bstreamlit\b|\bimport st\b',
    'Dash/Plotly Dash': r'\bimport dash\b|\bfrom dash\b',
    'Gradio': r'\bgradio\b',
    'SQL / DB driver': r'\bsqlalchemy\b|\bpsycopg2\b|\bsqlite3\b|\bpymysql\b|\bpymongo\b|CREATE TABLE',
    'HTTP server / route': r'@app\.route|@router\.|uvicorn|gunicorn',
    'pytest / unittest': r'\bimport pytest\b|\bfrom unittest\b|\bdef test_',
    'Docker': r'\bFROM python:|\bdocker\b',
    'CI config': r'github/workflows|gitlab-ci|jenkins',
    'MLflow / DVC / W&B': r'\bmlflow\b|\bdvc\b|\bwandb\b',
    'joblib model load (inference)': r'joblib\.load',
}
hits = {k: [] for k in patterns}
for root, dirs, files in os.walk('.'):
    dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
    if 'report_sources' in root or 'logs' in root:
        continue
    for fn in files:
        p = Path(root) / fn
        if p.suffix.lower() not in {'.py', '.ipynb', '.md', '.txt', '.bat', '.sh', '.yml', '.yaml', '.cfg', '.toml'}:
            continue
        try:
            txt = p.read_text(encoding='utf-8', errors='ignore')
        except OSError:
            continue
        for k, pat in patterns.items():
            if re.search(pat, txt, re.I):
                hits[k].append(str(p).replace('\\', '/'))
print('\nSearch for application / service / persistence / test code:')
srch = []
for k, v in hits.items():
    status = 'NOT FOUND anywhere' if not v else f'{len(v)} file(s): ' + ', '.join(v[:4])
    srch.append({'capability': k, 'result': status})
    print(f'  {k:32s} {status}')
pd.DataFrame(srch).to_csv(TAB / 'capability_search.csv', index=False)

# ------------------------------------------------------ notebook cell inventory
nbrows = []
for f in sorted(Path('notebooks').glob('*.ipynb')):
    nb = json.loads(f.read_text(encoding='utf-8'))
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    md_cells = [c for c in nb['cells'] if c['cell_type'] == 'markdown']
    execs = [c.get('execution_count') for c in code_cells]
    errs = sum(1 for c in code_cells for o in c.get('outputs', []) if o.get('output_type') == 'error')
    imgs = sum(1 for c in code_cells for o in c.get('outputs', [])
               for k in o.get('data', {}) if k.startswith('image'))
    loc = sum(len(''.join(c['source']).splitlines()) for c in code_cells)
    nbrows.append({'notebook': f.name, 'size_MB': round(f.stat().st_size / 1024**2, 2),
                   'cells': len(nb['cells']), 'code_cells': len(code_cells), 'markdown_cells': len(md_cells),
                   'code_lines': loc, 'cells_with_stored_error': errs, 'embedded_images': imgs,
                   'execution_counts': str([e for e in execs]),
                   'kernel': nb.get('metadata', {}).get('kernelspec', {}).get('display_name', ''),
                   'python': nb.get('metadata', {}).get('language_info', {}).get('version', '')})
nbi = pd.DataFrame(nbrows)
nbi.to_csv(TAB / 'notebook_inventory.csv', index=False)
print('\nNotebook inventory:')
print(nbi[['notebook', 'size_MB', 'cells', 'code_cells', 'code_lines', 'cells_with_stored_error', 'embedded_images']].to_string(index=False))
print('\nTotal notebook code lines:', nbi.code_lines.sum())
