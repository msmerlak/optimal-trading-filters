"""Output locations, independent of the caller's working directory."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "arxiv"
DATA = HERE / "data"
FIGURES = PAPER / "figures"
ADDITIONAL = HERE / "additional"

for directory in (DATA, FIGURES, ADDITIONAL):
    directory.mkdir(exist_ok=True)
