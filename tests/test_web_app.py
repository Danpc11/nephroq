"""The in-browser app (web/index.html, stlite) mounts an explicit list of files.
If app_web.py, or a module it imports, starts importing another local module
that the page does not mount, the published app breaks while every other test
passes. These tests keep the list and the import closure in step, and keep the
page's Python requirements to packages Pyodide provides."""
import ast
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC = os.path.join(ROOT, "src")
PAGE = os.path.join(ROOT, "web", "index.html")


def _mounted():
    html = open(PAGE, encoding="utf8").read()
    return set(re.findall(r'"((?:src|calibration)/[^"]+|app_web\.py)"', html)), html


def _top_level_imports(path):
    """Module-level imports only: function-local imports run only on code paths
    the app does not take (e.g. the validation pipeline)."""
    tree = ast.parse(open(path, encoding="utf8").read())
    names = set()
    for node in tree.body:
        nodes = [node]
        if isinstance(node, (ast.Try, ast.If)):
            nodes = list(ast.walk(node))
        for n in nodes:
            if isinstance(n, ast.Import):
                names |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                names.add(n.module.split(".")[0])
    return names


def _local_closure(entry):
    local = {f[:-3] for f in os.listdir(SRC) if f.endswith(".py")}
    seen, todo = set(), [entry]
    while todo:
        path = todo.pop()
        for name in _top_level_imports(path) & local:
            if name not in seen:
                seen.add(name)
                todo.append(os.path.join(SRC, name + ".py"))
    return seen


def test_page_mounts_every_local_module_the_app_imports():
    files, _ = _mounted()
    needed = {f"src/{m}.py" for m in _local_closure(os.path.join(ROOT, "app_web.py"))}
    missing = needed - files
    assert not missing, f"add to web/index.html FILES: {sorted(missing)}"
    assert "app_web.py" in files
    for f in files:
        assert os.path.exists(os.path.join(ROOT, f)), f


def test_page_requirements_are_pyodide_packages_and_cover_the_app():
    _, html = _mounted()
    req = set(re.findall(r'requirements:\s*\[([^\]]*)\]', html)[0].replace('"', "").replace(" ", "").split(","))
    third_party = set()
    for path in [os.path.join(ROOT, "app_web.py")] + [
            os.path.join(SRC, m + ".py") for m in _local_closure(os.path.join(ROOT, "app_web.py"))]:
        third_party |= _top_level_imports(path)
    third_party -= {f[:-3] for f in os.listdir(SRC) if f.endswith(".py")}
    pip_name = {"sklearn": "scikit-learn"}
    import sys
    stdlib_or_bundled = set(sys.stdlib_module_names) | {"streamlit"}   # stlite bundles streamlit
    needed = {pip_name.get(m, m) for m in third_party} - stdlib_or_bundled
    assert needed <= req, f"add to web/index.html requirements: {sorted(needed - req)}"
    assert not ({"torch", "zuko", "statsmodels"} & req)    # not needed in the app
