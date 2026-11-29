#!/usr/bin/env bash
# Build the Canvas zip PG-##.zip from the committed repo.
#   bash scripts/make_submission_zip.sh <group number> [--with-data]
# Needs submission/Statement_of_Independent_Work.pdf (kept out of git: it has student IDs).
# README.pdf is generated from README.md with pandoc. --with-data also copies the built
# ConvGRU windows from data/rebuilt_windows/ (about 630 MB; the 561 CSVs are already in git).
set -euo pipefail

GROUP="${1:?usage: make_submission_zip.sh <group number> [--with-data]}"
WITH_DATA="${2:-}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$REPO/dist/PG-$GROUP"
SOIW="$REPO/submission/Statement_of_Independent_Work.pdf"

[ -z "$(git -C "$REPO" status --porcelain)" ] || echo "Warning: uncommitted changes are not included (zip is built from HEAD)" >&2
[ -f "$SOIW" ] || { echo "Missing $SOIW" >&2; exit 1; }

rm -rf "$OUT" "$OUT.zip"
mkdir -p "$OUT/source_code"
git -C "$REPO" archive HEAD | tar -x -C "$OUT/source_code"
rm -rf "$OUT/source_code/scripts"

# xelatex + Unicode fonts: the README uses ├── trees and → arrows, which pdflatex and Helvetica cannot print
pandoc "$REPO/README.md" -o "$OUT/README.pdf" --pdf-engine=xelatex \
  -V mainfont="Arial Unicode MS" -V monofont=Menlo -V geometry:margin=2cm
cp "$SOIW" "$OUT/"

if [ "$WITH_DATA" = "--with-data" ]; then
  cp -R "$REPO/data/rebuilt_windows/." "$OUT/source_code/data/rebuilt_windows/"
fi

(cd "$REPO/dist" && zip -qr "PG-$GROUP.zip" "PG-$GROUP")
du -h "$REPO/dist/PG-$GROUP.zip"
