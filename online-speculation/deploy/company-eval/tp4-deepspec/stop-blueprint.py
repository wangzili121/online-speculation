"""Stop one standalone Blueprint plan while preserving its results."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    run_path(str(Path(__file__).with_name("stop-plan.py")), run_name="__main__")
