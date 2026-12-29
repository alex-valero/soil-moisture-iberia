"""
Git "clean" filter: strip outputs from a Jupyter notebook before it is stored in git.

Git pipes the notebook through this script on `git add`; the file on disk keeps its
outputs (figures, prints), only the committed version is cleaned. This keeps the repo
small (the ROCK-PCA notebook is ~7 MB with outputs, a few KB without) and the diffs
readable. Standard library only, so it needs no extra install.

Activated once per clone (see README):
    git config filter.stripoutput.clean ".virtenv/Scripts/python.exe tools/strip_notebook_outputs.py"
    git config filter.stripoutput.smudge cat
"""
import json
import sys


def strip(nb: dict) -> dict:
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        cell.get("metadata", {}).pop("execution", None)
    nb.get("metadata", {}).pop("widgets", None)
    return nb


def main():
    raw = sys.stdin.buffer.read().decode("utf-8")
    try:
        nb = json.loads(raw)
    except json.JSONDecodeError:
        sys.stdout.buffer.write(raw.encode("utf-8"))  # not valid JSON: pass through untouched
        return
    indent = 1 if raw.startswith('{\n "') else 2
    out = json.dumps(strip(nb), indent=indent, ensure_ascii=False) + "\n"
    sys.stdout.buffer.write(out.encode("utf-8"))


if __name__ == "__main__":
    main()
