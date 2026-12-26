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

# Verify independent one-click launcher (no GPU or network needed).
one=json.loads((root/"ACE_Music_OneClick.ipynb").read_text())
assert one["metadata"]["accelerator"]=="GPU"
start_cells=[c for c in one["cells"] if c["cell_type"]=="code"]
assert len(start_cells)==1
start_text="".join(start_cells[0]["source"])
start_tree=ast.parse(start_text,filename="one-click")
assert start_cells[0]["execution_count"] is None and not start_cells[0]["outputs"]
assert "google.colab.kernel.proxyPort" in start_text and "serve_kernel_port_as_iframe" in start_text
assert "prepare(profile,WITH_DSPARK)" in start_text and "_show_ace()" in start_text
assert "ACE_Music_OneClick.ipynb" in (root/"README.md").read_text()
print("OK: single START cell parses, setup/start and private proxy link are present.")

# Verify the real One Click policy separately (it intentionally differs from quality auto).
fast_func=next(node for node in ast.walk(start_tree) if isinstance(node,ast.FunctionDef) and node.name=="choose_profile")
fast_space={}
exec(compile(ast.Module(body=[fast_func],type_ignores=[]),"<one-click-profile>","exec"),fast_space)
fast=fast_space["choose_profile"]
assert fast(g(15000,"7.5"),"fast-auto")["name"]=="stream-int4"
assert fast(g(10000,"7.5"),"fast-auto")["name"]=="safe-int4"
assert fast(g(22000,"8.9"),"fast-auto")["name"]=="fast-int4"
assert fast(g(39000,"8.0"),"fast-auto")["precision"]=="int4"
assert fast(g(79000,"9.0"),"fast-fp8")["precision"]=="fp8"
assert fast(g(22000,"8.9"),"fast-fp8")["precision"]=="fp8"
assert fast(g(39000,"8.0"),"auto")["precision"]=="bf16"
for card,mode in [(g(39000,"8.0"),"fast-fp8"),(g(15000,"7.5"),"fast-fp8"),(g(10000,"8.9"),"fast-fp8"),(g(15000,"7.5"),"fast-int4")]:
    try:
        fast(card,mode)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Must reject {mode} on {card}")
assert "VLLM_CACHE_ROOT" in start_text and "save_compile_cache(profile)" in start_text
assert "PERSIST_MODELS = True" in start_text and "PERSIST_COMPILE_CACHE = True" in start_text
print("OK: 11 Fast Auto/FP8 policy cases and persistent model/compiler cache wiring.")
