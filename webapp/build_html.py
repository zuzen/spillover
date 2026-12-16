from pathlib import Path
root=Path(__file__).resolve().parent
html=(root/'template.html').read_text(encoding='utf-8')
data=(root/'data.json').read_text(encoding='utf-8').replace('</','<\\/')
(root/'index.html').write_text(html.replace('__DATA__',data),encoding='utf-8')
