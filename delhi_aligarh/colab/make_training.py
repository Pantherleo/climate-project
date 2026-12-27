from pathlib import Path
import hashlib,json
p=Path('colab')
src=(p/'full.py').read_text(encoding='utf-8-sig').replace('DIGEST',hashlib.sha256((p/'regional.npz').read_bytes()).hexdigest())
cells=[]
for part in src.split('# %%'):
 compile(part,'training','exec')
 cells.append(dict(cell_type='code',execution_count=None,outputs=[],metadata={},source=part.splitlines(True)))
(p/'Delhi_Regional_Training.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3')),cells=cells)))
