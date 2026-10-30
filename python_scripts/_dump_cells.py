import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "notebooks" / "04_exploratory" / "comparison.ipynb", encoding="utf-8") as f:
    nb = json.load(f)

for i in [4, 5, 6, 7, 10, 12, 13, 14, 15, 16, 19, 20, 21, 22, 23, 25]:
    src = "".join(nb["cells"][i].get("source", []))
    out = ROOT / "python_scripts" / f"_cell_{i}.py"
    with open(out, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"wrote cell {i} ({len(src.splitlines())} lines)")
