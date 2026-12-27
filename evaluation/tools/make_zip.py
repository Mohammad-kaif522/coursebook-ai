"""Build Coursebook.zip without keys, virtual environments, caches or backups."""
import re, sys, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
SKIP = {'.venv', '.cache', '__pycache__', 'backup', '.git', 'node_modules', '.DS_Store', '.env', 'syllabus.pdf'}
out = ROOT/'Coursebook.zip'
tmp = ROOT/'Coursebook.zip.part'
n = 0
with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ROOT.rglob('*')):
        rel = p.relative_to(ROOT)
        if not p.is_file() or any(x in SKIP for x in rel.parts) or p.suffix in ('.zip', '.part', '.pyc'):
            continue
        data = p.read_bytes()
        if re.search(rb'gsk_[A-Za-z0-9]{20,}', data):
            tmp.unlink(); sys.exit(f'Refusing to package: {rel} looks like it contains a Groq key')
        info = zipfile.ZipInfo('Coursebook/'+rel.as_posix(), (2026, 12, 27, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = (0o755 if p.suffix == '.command' else 0o644) << 16
        z.writestr(info, data); n += 1
tmp.replace(out)
print(out, n, 'files', round(out.stat().st_size/1e6, 1), 'MB')
