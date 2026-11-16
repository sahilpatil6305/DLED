#!/usr/bin/env bash
# List (default) or delete (--yes) the per-epoch checkpoints of the adversarial-training runs.
#
#   repro/tools/prune_at_ckpts.sh                 # dry run: lists everything, deletes nothing
#   repro/tools/prune_at_ckpts.sh --yes           # delete the listed files
#   repro/tools/prune_at_ckpts.sh [--yes] DIR     # other runs directory (default ~/DLED/runs)
#
# What it touches, and nothing else:
#   DIR/<run>/at_epoch<N>.pth   in run folders that ALSO contain at_last.pth.
# at_last.pth, training.log, per_sample.csv, the baseline checkpoint and every other file stay.
# at_epoch<N>.pth that is byte-identical to at_last.pth is a pure duplicate (the last epoch); the others
# are older epochs that no attack or report number uses (repro/attack/* reads at_last.pth only).
# Refuses to run while an at_train.py / run_attack.py process of anyone is alive.
set -u
YES=0
RUNS="$HOME/DLED/runs"
for a in "$@"; do
  case "$a" in
    --yes) YES=1 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) RUNS="$a" ;;
  esac
done
RUNS=$(cd "$RUNS" 2>/dev/null && pwd -P) || { echo "runs directory not found: $RUNS"; exit 1; }

PAT='python[0-9.]* .*(at_train|run_attack)\.py'
if pgrep -f "$PAT" >/dev/null 2>&1; then
  echo "A training or attack process is running (pgrep: at_train.py / run_attack.py). Not touching anything."
  pgrep -af "$PAT" | cut -c1-160
  exit 1
fi

fmt() { awk -v b="$1" 'BEGIN{printf "%.2f GB", b/1e9}'; }
total=0; n=0
echo "Runs directory: $RUNS"
echo
echo "== candidates (per-epoch checkpoints next to an at_last.pth) =="
for d in "$RUNS"/*/; do
  d=${d%/}
  [ -f "$d/at_last.pth" ] || continue
  last_size=$(stat -c %s "$d/at_last.pth")
  for f in "$d"/at_epoch[0-9]*.pth; do
    [ -f "$f" ] || continue
    sz=$(stat -c %s "$f")
    if [ "$sz" = "$last_size" ] && cmp -s "$f" "$d/at_last.pth"; then why="identical to at_last.pth"; else why="older epoch"; fi
    printf '%10s  %-28s %s/%s\n' "$(fmt "$sz")" "$why" "$(basename "$d")" "$(basename "$f")"
    total=$((total + sz)); n=$((n + 1))
    if [ "$YES" = 1 ]; then
      case "$f" in "$RUNS"/*/at_epoch[0-9]*.pth) rm -v -- "$f" ;; *) echo "SKIPPED (outside pattern): $f" ;; esac
    fi
  done
done
echo
if [ "$YES" = 1 ]; then echo "deleted $n files, freed about $(fmt "$total")"; else echo "DRY RUN: $n files, would free about $(fmt "$total"). Nothing deleted. Add --yes to delete."; fi

echo
echo "== files that are KEPT (all other checkpoints under the runs directory) =="
find "$RUNS" -name '*.pth' -printf '%s\t%p\n' 2>/dev/null | sort -n | while IFS=$'\t' read -r s p; do
  case "$(basename "$p")" in at_epoch[0-9]*.pth) [ -f "$(dirname "$p")/at_last.pth" ] && continue ;; esac
  printf '%10s  %s\n' "$(fmt "$s")" "${p#$RUNS/}"
done
echo
df -h "$RUNS" | tail -1
