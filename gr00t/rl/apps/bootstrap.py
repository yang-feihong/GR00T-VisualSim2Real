"""Import setup shared by supported manipulation application entries."""
import sys
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
LOWLEVEL_ROOT = SCRIPT_ROOT / 'third_party' / 'visual_wholebody_lowlevel'


def configure_lowlevel_import_path():
    path = str(LOWLEVEL_ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)
