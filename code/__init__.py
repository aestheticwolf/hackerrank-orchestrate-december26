"""Project package namespace for command-line module execution."""
from pathlib import Path
import sys

_CODE_ROOT = str(Path(__file__).resolve().parent)
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)
