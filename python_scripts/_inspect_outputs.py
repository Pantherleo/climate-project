import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "notebooks" / "04_exploratory" / "comparison.ipynb", encoding="utf-8") as f:
    nb = json.load(f)

for i in [5, 6, 7, 12, 13, 14, 15, 16, 19, 20, 21, 22, 23, 25]:
    c = nb["cells"][i]
    texts = []
    for o in c.get("outputs", []):
        if o.get("output_type") == "stream":
            texts.append("".join(o.get("text", [])))
        elif o.get("output_type") == "execute_result":
            texts.append("".join(o.get("data", {}).get("text/plain", [])))
        elif o.get("output_type") == "error":
            texts.append(o.get("ename", "") + ": " + o.get("evalue", "")[:200])
    joined = "\n".join(texts)
    # keep metric-looking parts
    lines = [ln for ln in joined.splitlines() if any(k in ln for k in [
        "LSTM", "BiLSTM", "ConvLSTM", "XGBoost", "Holt", "ARIMA", "Ensemble",
        "MAE", "R2", "MAPE", "Base Models", "Model Performance", "Hybrid", "weight"
    ])]
    print("=" * 80)
    print(f"CELL {i} exec={c.get('execution_count')} n_out={len(c.get('outputs', []))}")
    chunk = "\n".join(lines[:40]).encode("ascii", "replace").decode("ascii")
    print(chunk)
