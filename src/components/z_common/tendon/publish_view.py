"""Build a standalone interactive viewer page for the tendon CAD.

Reads `artifacts/ri_tendon_module/geometry.b64` (written by `build_cad`) and
`viewer.template.html`, and writes `artifacts/ri_tendon_module/ri-tendon-assembly.html`.
Open that file in a browser. Missing inputs are errors.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SOURCE = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/ri_tendon_module'

PAGE_STYLE = """
:root{--font-size-base:15px}
html,body{margin:0;background:#fff;color:#202c39;font:var(--font-size-base)/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Helvetica Neue",Arial,sans-serif}
body{max-width:1180px;margin:0 auto;padding:16px}
h2{font-size:1.25em;margin:0}
.viz-controls{display:flex;flex-wrap:wrap;gap:.6em 1em;align-items:end}
.form-label{display:flex;flex-direction:column;gap:.3em;font-size:.9em;color:#596575}
.form-select{font:inherit;color:#202c39;padding:.4em .6em;border:1px solid #c7d1db;border-radius:6px;background:#fff}
.btn{font:inherit;padding:.4em .9em;border:1px solid #c7d1db;border-radius:6px;background:#fff;color:#202c39;cursor:pointer}
.btn:hover{background:#eaf0f5}
.form-range{accent-color:#273d55}
.form-check{display:flex;align-items:center;gap:.4em;font-size:.95em}
.text-small{font-size:.88em}
.tabular-nums{font-variant-numeric:tabular-nums}
"""


def build_page() -> Path:
    template = SOURCE / 'viewer.template.html'
    geometry = OUT / 'geometry.b64'
    for path in (template, geometry):
        if not path.is_file():
            raise FileNotFoundError(f'{path}: run build_cad first' if path == geometry else path)
    fragment = template.read_text(encoding='utf-8')
    if fragment.count('%%DATA%%') != 1:
        raise RuntimeError(f'{template}: expected exactly one %%DATA%% placeholder')
    fragment = fragment.replace('%%DATA%%', geometry.read_text().strip())
    page = (
        '<!doctype html>\n<html lang="zh">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f'<title>腱传动 CAD</title>\n<style>{PAGE_STYLE}</style>\n</head>\n<body>\n{fragment}\n</body>\n</html>\n'
    )
    out = OUT / 'ri-tendon-assembly.html'
    out.write_text(page, encoding='utf-8')
    return out


def main() -> None:
    out = build_page()
    print(f'Viewer: {out} ({out.stat().st_size / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
