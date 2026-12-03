"""Run the main experiment from any working directory."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    raise SystemExit(subprocess.call([sys.executable, str(root / "experiments" / "main_new.py"), *sys.argv[1:]], cwd=root / "experiments"))
