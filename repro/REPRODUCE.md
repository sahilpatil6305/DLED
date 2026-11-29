# Reproducing and verifying the results

Three levels, from cheapest to most expensive. Level 1 needs only a CPU and the released result files.

## Level 1 - verify the tables from the released per-sample results (minutes, CPU)
1. Download `dled_results_bundle.tar.gz` and `SHA256SUMS_results.txt` from the GitHub release; extract into an empty folder `R`.
2. `cd R && sha256sum -c SHA256SUMS_results.txt`
3. `python repro/attack/verify_results.py --runs R` - must print `PASS` (40 cells: E1/E2/E3R/E4 at 1/255 and 4/255, five models, worst case over the margin and CE losses, tolerance 0.05 points).
4. Paired tests: `python repro/attack/compare_at.py --help` (options `--envelope`, `--clean_correct`, `--holm`); the default output is the table in the paper.

## Level 2 - re-run the attacks on the released checkpoints (about 80 GPU-hours)
Checkpoint hashes: CHECKPOINTS.md. Needs the dataset layout of `repro/README.md`, the released checkpoints (hashes in `SHA256SUMS_checkpoints.txt`), `repro/data/paper_samples.csv`, a GPU with at least 4 GB free, and code at tag `attack-frozen-20261105`.
`DRY_RUN=1 repro/attack/queue_final.sh <baseline run folder>` prints the ten commands; without `DRY_RUN` it runs them one at a time (`nohup ... &`). Then `python repro/attack/verify_results.py --runs ~/DLED/runs`. Decisions use fp16 and depend on batch composition (8-30 flips per run), so exact equality is expected only with the same GPU/driver; otherwise use `--tol 6` (the 95% interval at n=300).

## Level 3 - retrain (about 13.6 h baseline + 4 x 6.5 h defences)
`repro/README.md` steps 1-8 train the baseline; `repro/adv_train/queue_at.sh <baseline run folder>` trains the four defences. Training is not bit-reproducible, so expect statistical agreement only. Anchors: calibrated thresholds tau = 0.0107 / 0.0286 / 0.0419 (per class), clean reload accuracy 76.93, detection rate 10.83, unknown-as-real 69.1.

## Rules
Attack code is frozen (tag `attack-frozen-20261105`): do not modify `run_attack.py`, `dled_attack.py`, `freq_torch.py`. One GPU job at a time (training about 5.3 GiB, attack about 3.6 GB on the 8 GiB slice). Keep 30 GB free on the run disk; `repro/tools/prune_at_ckpts.sh` lists what can be deleted.
