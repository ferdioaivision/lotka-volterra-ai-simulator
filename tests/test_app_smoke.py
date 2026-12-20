import py_compile
from pathlib import Path


def test_app_compiles_cleanly():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    py_compile.compile(str(app_path), doraise=True)
