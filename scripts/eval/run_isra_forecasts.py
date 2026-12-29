"""Export the frozen G3 forecasts and run temporal attribution."""

from pathlib import Path
import sys

if __name__ == "__main__":
    launcher = Path(__file__).resolve()
    sys.path.insert(0, str(launcher.parents[2] / "src"))
    from meteomesh.attribution.pipeline import cli

    cli(launcher)
