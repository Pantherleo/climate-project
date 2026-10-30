import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "notebooks" / "04_exploratory" / "comparison.ipynb", encoding="utf-8") as f:
    nb = json.load(f)

print("n_cells", len(nb["cells"]))
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    first = src.strip().splitlines()[:10]
    print("=" * 80)
    print(f"CELL {i} type={c['cell_type']} exec={c.get('execution_count')} lines={len(src.splitlines())}")
    for line in first:
        print(" ", line[:160])
