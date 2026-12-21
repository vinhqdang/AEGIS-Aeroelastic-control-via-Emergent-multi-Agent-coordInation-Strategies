#!/bin/bash
# Build marked-changes PDFs of the manuscript and supplement: the version
# submitted to Array (commit cbde4bd) against the current paper/ sources.
# Output: paper/array_marked_changes.pdf, paper/array_supplemental_marked_changes.pdf
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(mktemp -d)
git -C "$ROOT" archive cbde4bd paper | tar -x -C "$WORK" && mv "$WORK/paper" "$WORK/old"
cp -r "$ROOT/paper" "$WORK/new"
cd "$WORK/new"
rm -f *.bbl ../old/*.bbl
# the removed reference is still cited in the struck-out text
python3 - "$WORK" <<'P'
import re, sys
s = open(sys.argv[1] + '/old/refs_extra.bib').read()
m = re.search(r'@\w+\{shalymov2020feathers,.*?\n\}\n', s, re.S)
open('refs.bib', 'a').write('\n' + m.group(0))
P
CFG='PICTUREENV=(?:picture|DIFnomarkup|tabular|tabularx|longtable|algorithmic|algorithm)[\w\d*@]*'
for f in array array_supplemental; do
  latexdiff --flatten --math-markup=coarse --graphics-markup=none --config="$CFG" \
    "../old/$f.tex" "$f.tex" > "${f}_diff.tex" 2>/dev/null
  sed -i 's/Table~\\ref{tab:probes}/the deleted probe table/' "${f}_diff.tex"
  pdflatex -interaction=nonstopmode "${f}_diff" >/dev/null 2>&1 || true
  bibtex "${f}_diff" >/dev/null 2>&1 || true
  pdflatex -interaction=nonstopmode "${f}_diff" >/dev/null 2>&1 || true
  pdflatex -interaction=nonstopmode "${f}_diff" >/dev/null 2>&1 || true
  cp "${f}_diff.pdf" "$ROOT/paper/${f}_marked_changes.pdf"
done
rm -rf "$WORK"
