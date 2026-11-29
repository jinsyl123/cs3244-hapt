#!/usr/bin/env bash
# Download the HAPT dataset (UCI dataset 341) into data/raw/hapt/ (RawData/, Train/, Test/, features.txt, ...).
#   bash data/get_hapt.sh
set -euo pipefail

NAME='smartphone+based+recognition+of+human+activities+and+postural+transitions'
URL="https://archive.ics.uci.edu/static/public/341/${NAME}.zip"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$REPO/data/raw/hapt"

if [ -d "$DEST/RawData" ]; then echo "Already there: $DEST"; exit 0; fi

ZIP="$REPO/data/${NAME}.zip"
[ -f "$ZIP" ] || curl -L --fail -o "$ZIP" "$URL"
mkdir -p "$DEST"
unzip -q -o "$ZIP" -d "$DEST"
# Some UCI downloads wrap the files in an inner zip
for inner in "$DEST"/*.zip; do [ -e "$inner" ] && unzip -q -o "$inner" -d "$DEST"; done

[ -d "$DEST/RawData" ] && [ -f "$DEST/Train/X_train.txt" ] || { echo "Unexpected layout in $DEST" >&2; exit 1; }
echo "HAPT ready: $DEST"
