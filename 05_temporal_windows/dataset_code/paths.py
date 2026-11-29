"""Where the data lives. Everything is under the repo-root data/ folder (see data/README.md)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HAPT = REPO / 'data/raw/hapt'                  # original HAPT dataset: bash data/get_hapt.sh
REBUILT = REPO / 'data/rebuilt_windows'   # our window-length datasets (written by the export scripts)
