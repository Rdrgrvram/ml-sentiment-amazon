"""Compatibilidad: la aplicación principal vive en parte2/app/streamlit_app.py."""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

runpy.run_path(str(Path(__file__).parent / "app" / "streamlit_app.py"), run_name="__main__")
