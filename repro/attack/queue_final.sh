#!/usr/bin/env bash
# The ten attack runs behind the paper's final tables (5 models x 2 losses), exactly as they were run.
#
#   repro/attack/queue_final.sh <baseline run folder> [samples.csv]
#   DRY_RUN=1 repro/attack/queue_final.sh <baseline run folder>      # print the ten commands, run nothing
#
# Inputs
#   baseline run folder   e.g. ~/DLED/runs/20261024-152447_baseline_noefs  (holds ckpt_best.pth and DLED_NOEFS.log)
#   samples.csv           the paired image list; default repro/data/paper_samples.csv (see repro/data/README.md).
#                         Every model is attacked on the SAME 100 images per label (paired tests).
#   AT run folders        the newest run folders named *_ft_clean, *_at_pgd, *_at_evat, *_at_reject under
#                         $DLED_RUNS (default ~/DLED/runs) that contain at_last.pth, i.e. the output of
#                         repro/adv_train/queue_at.sh. Override with FT_CLEAN_RUN, AT_PGD_RUN, AT_EVAT_RUN, AT_REJECT_RUN.
# Settings: 100 images per label, eps 1 2 4 8 /255, 200 steps, one restart, losses margin and ce.
# The attack code is frozen at git tag attack-frozen-20261105; do not edit run_attack.py, dled_attack.py or freq_torch.py.
# GPU only, one job at a time, about 7.5-9.3 h per run (about 80 h in total on an 8 GB T4 slice).
# Detached:  nohup repro/attack/queue_final.sh <baseline run folder> > ~/DLED/runs/queue_final.log 2>&1 &
# Results:   ~/DLED/runs/RUNS_INDEX.txt ; then  python repro/attack/verify_results.py --runs ~/DLED/runs
set -u
BASE="${1:?usage: queue_final.sh <baseline run folder> [samples.csv]}"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
SAMPLES="${2:-repro/data/paper_samples.csv}"
RUNS="${DLED_RUNS:-$HOME/DLED/runs}"
DRY="${DRY_RUN:-0}"

[ -d "$BASE" ] || { echo "baseline run folder not found: $BASE"; exit 1; }
[ -f "$SAMPLES" ] || { echo "paired image list not found: $SAMPLES (see repro/data/README.md)"; exit 1; }
[ "$DRY" = 1 ] || source repro/env.sh > /dev/null

if [ "$DRY" != 1 ] && pgrep -f 'python[0-9.]* .*(at_train|run_attack)\.py' > /dev/null 2>&1; then
  echo "a training or attack process is already running; not starting"; exit 1
fi

find_run() {   # newest run folder named *_$1 that holds at_last.pth
  local d
  for d in $(ls -td "$RUNS"/*_"$1" 2>/dev/null); do
    [ -f "$d/at_last.pth" ] && { echo "$d"; return 0; }
  done
  return 1
}
declare -A RD
RD[ft_clean]="${FT_CLEAN_RUN:-$(find_run ft_clean)}"
RD[at_pgd]="${AT_PGD_RUN:-$(find_run at_pgd)}"
RD[at_evat]="${AT_EVAT_RUN:-$(find_run at_evat)}"
RD[at_reject]="${AT_REJECT_RUN:-$(find_run at_reject)}"
for n in ft_clean at_pgd at_evat at_reject; do
  [ -n "${RD[$n]}" ] && [ -f "${RD[$n]}/at_last.pth" ] || {
    [ "$DRY" = 1 ] && RD[$n]="<$n run folder>" || { echo "no $n run with at_last.pth under $RUNS (run repro/adv_train/queue_at.sh first)"; exit 1; }; }
done

go() {   # run (or print) one logged run
  if [ "$DRY" = 1 ]; then echo "repro/run.sh $*"; else repro/run.sh "$@"; echo "[$(date -Is)] $1 finished (exit $?)"; fi
}

echo "[$(date -Is)] final queue start | samples $SAMPLES | baseline $BASE"
for L in margin ce; do
  go "baseline_final_$L" python repro/attack/run_attack.py --run "$BASE" --samples_csv "$SAMPLES" \
      --n_per_class 100 --eps 1 2 4 8 --steps 200 --loss "$L"
  for n in ft_clean at_pgd at_evat at_reject; do
    go "${n}_final_$L" python repro/attack/run_attack.py --ckpt "${RD[$n]}/at_last.pth" --log "${RD[$n]}/training.log" \
        --samples_csv "$SAMPLES" --n_per_class 100 --eps 1 2 4 8 --steps 200 --loss "$L"
  done
done
echo FINAL_DONE
