from pathlib import Path
import hashlib,json
p=Path('colab')
src=(p/'training_v2.py').read_text(encoding='utf-8-sig').replace('DIGEST',hashlib.sha256((p/'regional_checked.npz').read_bytes()).hexdigest())
src=src.replace('RUNID',hashlib.sha256(src.encode()).hexdigest()[:16])
cells=[dict(cell_type='markdown',metadata={},source=['# Delhi | Checked development run\n','Upload regional_checked.npz. Cells 1-4 check the input, prepare hourly lags and smoke-test nine model families. Run the final cell for 72 one-hour fits. Checkpoints contain forecasts and diagnostics in the current runtime. Download them before disconnecting. No held-out test data included.'])]
for part in src.split('# %%'):
 compile(part,'training','exec')
 cells.append(dict(cell_type='code',execution_count=None,outputs=[],metadata={},source=part.splitlines(True)))
(p/'Delhi_Regional_Checked.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3')),cells=cells)))

