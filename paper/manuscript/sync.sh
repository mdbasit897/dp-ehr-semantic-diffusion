#!/usr/bin/env bash
# Copy the generated, verified artefacts into the Overleaf folder. Never edit the copies.
set -euo pipefail
cd "$(dirname "$0")"
OUT=../out
for f in numbers.tex table_main.tex table_ablation.tex; do cp "$OUT/$f" "$f"; done
mkdir -p figures
for f in fig_framework.pdf fig_privacy_utility.pdf fig_code_frequency.pdf; do cp "$OUT/$f" "figures/$f"; done
cp ../out/provenance.json verification/provenance.json
echo "synced generated artefacts from paper/out"
