#!/usr/bin/env bash
# Build the submission PDFs from <paper_dir>/main.tex:
#   main_paper.pdf    pages 1..N   (main text + references)
#   supplementary.pdf pages N+1..  (appendix, starts with its own heading)
#   main_full.pdf     the single-file PDF both are cut from
# N is the MainPages label that main.tex writes to main.aux at the \clearpage before \appendix,
# so numbering and cross-references are identical to the single-file PDF.
#
# Usage: bash scripts/make_paper_pdfs.sh [paper_dir] [out_dir]
#   paper_dir default: /home/yuchen/projects/FedQHD/paper ; out_dir default: <paper_dir>/build
# TeX engine: $TECTONIC, else `tectonic` on PATH, else latexmk.
set -euo pipefail

PAPER="$(cd "${1:-/home/yuchen/projects/FedQHD/paper}" && pwd)"
OUT="${2:-$PAPER/build}"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

cp -r "$PAPER"/main.tex "$PAPER"/main.bib "$PAPER"/aamas.cls "$PAPER"/ACM-Reference-Format.bst "$PAPER"/figures "$WORK"/
# CC-BY logo of the AAMAS copyright block; a blank stand-in if it is missing from the repo
if [ -f "$PAPER/by.png" ]; then cp "$PAPER/by.png" "$WORK/"; else
python3 - "$WORK/by.png" <<'EOF'
import struct, sys, zlib
w, h = 88, 31
raw = b''.join(b'\x00' + b'\xff' * 3 * w for _ in range(h))
c = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
open(sys.argv[1], 'wb').write(b'\x89PNG\r\n\x1a\n' + c(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                              + c(b'IDAT', zlib.compress(raw)) + c(b'IEND', b''))
EOF
fi

TEC="${TECTONIC:-$(command -v tectonic || true)}"
cd "$WORK"
if [ -n "$TEC" ]; then
  "$TEC" -X compile --keep-intermediates --keep-logs main.tex > build.log 2>&1 || { tail -40 build.log; exit 1; }
elif command -v latexmk > /dev/null; then
  latexmk -pdf -interaction=nonstopmode main.tex > build.log 2>&1 || { tail -40 build.log; exit 1; }
else
  echo "no TeX engine found: set TECTONIC=/path/to/tectonic" >&2; exit 1
fi

if grep -E "undefined" main.log; then echo "WARNING: undefined references or citations (see above)" >&2; fi
N=$(sed -n 's/^\\newlabel{MainPages}{{\([0-9]*\)}.*/\1/p' main.aux)
[ -n "$N" ] || { echo "MainPages label not found in main.aux" >&2; exit 1; }
TOTAL=$(pdfinfo main.pdf | awk '/^Pages:/{print $2}')

pdfseparate main.pdf "$WORK/p%03d.pdf"
pdfunite $(for i in $(seq 1 "$N"); do printf '%s/p%03d.pdf ' "$WORK" "$i"; done) "$OUT/main_paper.pdf"
pdfunite $(for i in $(seq $((N + 1)) "$TOTAL"); do printf '%s/p%03d.pdf ' "$WORK" "$i"; done) "$OUT/supplementary.pdf"
cp main.pdf "$OUT/main_full.pdf"
echo "main_paper.pdf: pages 1-$N | supplementary.pdf: pages $((N + 1))-$TOTAL | in $OUT"
