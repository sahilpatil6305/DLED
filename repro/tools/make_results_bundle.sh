#!/usr/bin/env bash
# Collect the small result files (no checkpoints, no images) of the ten final runs, the four clean
# evaluations and the margin run into one tar.gz with SHA256SUMS, for a GitHub release.
#   repro/tools/make_results_bundle.sh [runs folder] [output folder]
set -eu
RUNS="${1:-$HOME/DLED/runs}"; OUT="${2:-$HOME}"
FILES=$(cd "$RUNS" && ls -d *_final_margin *_final_ce *_clean_eval *_margins_baseline 2>/dev/null | while read d; do
  for f in per_sample.csv summary.json summary.txt; do [ -f "$d/$f" ] && echo "$d/$f"; done; done)
[ -n "$FILES" ] || { echo "no result folders under $RUNS"; exit 1; }
avail=$(df -Pk "$OUT" | awk 'NR==2{print $4}')
[ "$avail" -gt 51200 ] || { echo "less than 50 MB free in $OUT"; exit 4; }
cd "$RUNS"
tar czf "$OUT/dled_results_bundle.tar.gz.tmp" $FILES && mv "$OUT/dled_results_bundle.tar.gz.tmp" "$OUT/dled_results_bundle.tar.gz"
( cd "$RUNS" && sha256sum $FILES ) > "$OUT/SHA256SUMS_results.txt"
for c in "$RUNS"/*/ckpt_best.pth "$RUNS"/*/at_last.pth; do [ -f "$c" ] && sha256sum "$c"; done > "$OUT/SHA256SUMS_checkpoints.txt" 2>/dev/null || true
echo "wrote $OUT/dled_results_bundle.tar.gz, SHA256SUMS_results.txt, SHA256SUMS_checkpoints.txt"
