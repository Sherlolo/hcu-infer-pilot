"""Allow the Excel tests to run on nodes without a system openpyxl install."""
from importlib.util import find_spec
from pathlib import Path
import sys

if find_spec("openpyxl") is None or find_spec("et_xmlfile") is None:
    assets = Path(__file__).resolve().parents[2] / "skills" / "inference-perf-fill" / "assets"
    sys.path.insert(0, str(assets / "excel-deps.zip"))
