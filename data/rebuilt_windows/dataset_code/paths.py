"""Where the data lives. Everything is under the repo-root data/ folder (see data/README.md)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HAPT = REPO / 'data/raw/hapt'                  # original HAPT dataset (UCI dataset 341), in the repo
REBUILT = REPO / 'data/rebuilt_windows'   # our window-length datasets (written by the export scripts)
