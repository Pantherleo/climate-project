"""Check repository hygiene without executing notebooks or loading saved models."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Applied to source/text outputs, never to base64 plot payloads.
SECRET = re.compile(r"(?:AIza[\w-]{30,}|sk-(?:proj-)?[\w-]{30,}|ghp_[\w]{30,})")


def audit(root: Path) -> dict:
    errors, notes = [], []
    notebooks = sorted((root / "notebooks").rglob("*.ipynb"))
    scripts = sorted((root / "python_scripts").glob("*.py"))
    for path in notebooks:
        rel = path.relative_to(root).as_posix()
        try:
            nb = json.loads(path.read_text(encoding="utf-8-sig"))
            if nb.get("nbformat") != 4 or not isinstance(nb.get("cells"), list):
                raise ValueError("Expected a v4 notebook with cells")
            for index, cell in enumerate(nb["cells"], 1):
                source = "".join(cell.get("source", []))
                if SECRET.search(source):
                    errors.append(f"{rel}: cell {index}: possible embedded credential")
                if re.search(r"(?:[A-Za-z]:\\|/mnt/data/)", source):
                    notes.append(f"{rel}: cell {index}: legacy absolute path")
                for output in cell.get("outputs", []):
                    if output.get("output_type") == "error":
                        errors.append(f"{rel}: cell {index}: saved error output")
                    texts = ["".join(output.get("text", []))]
                    for mime, value in output.get("data", {}).items():
                        if mime.startswith("text/"):
                            texts.append("".join(value) if isinstance(value, list) else str(value))
                    if any(SECRET.search(t) for t in texts):
                        errors.append(f"{rel}: cell {index}: possible credential in text output")
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(f"{rel}: invalid notebook: {exc}")
    for path in scripts:
        source = path.read_text(encoding="utf-8-sig")
        try:
            ast.parse(source, filename=str(path))
        except SyntaxError as exc:
            errors.append(f"{path.name}: syntax error at line {exc.lineno}")
        if SECRET.search(source):
            errors.append(f"{path.name}: possible embedded credential")
    oversized = [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size}
                 for folder in ("models", "saved_models") for p in (root / folder).glob("*")
                 if p.is_file() and p.stat().st_size > 100 * 1024 * 1024]
    return {"notebooks_checked": len(notebooks), "scripts_checked": len(scripts),
            "errors": errors, "legacy_path_notes": notes,
            "local_model_files_above_100_MiB": oversized,
            "scope": "Static checks only; notebook execution and scientific validity are not verified."}


if __name__ == "__main__":
    result = audit(ROOT)
    print(json.dumps(result, indent=2))
    sys.exit(bool(result["errors"]))
