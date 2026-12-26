"""Static notebook validation; no models, networking, CUDA, or Colab required."""
import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
nb = json.loads((root / "ACE_Music_Colab.ipynb").read_text())
assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU"
code = []
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        text = "".join(cell["source"])
        code.append(ast.parse(text, filename=f"cell-{i}"))
        assert cell["execution_count"] is None and not cell["outputs"]

func = next(node for tree in code for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "choose_profile")
space = {}
exec(compile(ast.Module(body=[func], type_ignores=[]), "<profile>", "exec"), space)
choose = space["choose_profile"]
def g(free, cap):
    return {"free": free, "cap": cap}
assert choose(g(15000, "7.5"), "auto") == {
    "name": "safe-int4", "precision": "int4", "staged": True, "low": True, "dtype": "float16"}
assert choose(g(22000, "8.9"), "auto")["precision"] == "int8"
assert choose(g(39000, "8.0"), "auto")["precision"] == "bf16"
assert choose(g(79000, "9.0"), "safe-int4")["staged"]
stream = choose(g(15000, "7.5"), "stream-int4")
assert stream["precision"] == "int4" and stream["dtype"] == "float16" and not stream["staged"] and stream["low"]
try:
    choose(g(10000, "7.5"), "stream-int4")
except ValueError:
    pass
else:
    raise AssertionError("stream-int4 requires at least 12 GiB free")
try:
    choose(g(15000, "7.5"), "high-bf16")
except ValueError:
    pass
else:
    raise AssertionError("T4 must reject high-bf16")
assert "https://colab.research.google.com/github/FuzzsT/ACE/blob/main/ACE_Music_Colab.ipynb" in (root/"README.md").read_text()
print(f"OK: {len(code)} Python cells compile via AST; 7 GPU policy cases; Colab link.")
