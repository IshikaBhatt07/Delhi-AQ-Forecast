# Entry point for Streamlit Community Cloud. It lives in deploy/ so it uses deploy/requirements.txt
# (light, app only) instead of the root requirements.txt (which includes PyTorch for training).
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent.parent / "app.py"), run_name="__main__")
