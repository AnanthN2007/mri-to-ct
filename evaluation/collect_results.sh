#!/bin/bash
# Packs everything needed for the paper (tables, figures, CSVs, logs), without volumes or checkpoints.
cd "$(dirname "$0")" || exit 1
OUT=$(python -c "import config; print(config.OUT)") || exit 1
Z="$HOME/svara_journal_results_$(date +%d%b).tar.gz"
cd "$OUT" && find . -type f \( -name '*.csv' -o -name '*.md' -o -name '*.tex' -o -name '*.png' -o -name '*.pdf' -o -name '*.log' \) \
  -not -path './*/seg/*' -not -path './real_ct_test36/*' -print0 | tar --null -czf "$Z" -T - && ls -lh "$Z"
echo "Upload zips for SynthRAD (send separately):"; ls -lh "$OUT"/*/upload/*.zip 2>/dev/null || echo "  none yet"
