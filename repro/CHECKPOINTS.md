# Checkpoints behind the paper tables

SHA256 of the five models that were attacked (computed on the lab VM, 30 Nov 2026). After downloading, check with `shasum -a 256 <file>` (macOS) or `sha256sum <file>` (Linux).

| model | file | run folder | SHA256 |
|---|---|---|---|
| baseline (epoch 49) | `ckpt_best.pth` | `20261024-152447_baseline_noefs/dled_logs/test/DF40_FF_test_NOFE_all/` | `5d7c71c9b5e5c611292226abbbfcafd49189f67c272b67196f057415333b2096` |
| FT-clean | `at_last.pth` | `20261027-003230_ft_clean/` | `8d3effecaa22e03e0f9ac91ea8f839c19222d1a577c7f119e718b1070a613494` |
| PGD-AT | `at_last.pth` | `20261027-042301_at_pgd/` | `ee55bb7c0964716b646829b08259f69a43aa65ec4a1f3436bc1c05f6cf2174df` |
| EV-AT | `at_last.pth` | `20261027-132819_at_evat/` | `bdad1cd77057309b997ad3c982a8024b10908c96812e0f77bdd72c3f190a0720` |
| Rej-AT | `at_last.pth` | `20261027-223915_at_reject/` | `775b4d8ef7bcdde296b5ab66891691b52b568f1ee33e9355058df24d259d0cb1` |

Download: see the GitHub release notes (link added by the authors).

Layout expected by `repro/attack/queue_final.sh`: put each file back in a folder with the run-folder name above under `~/DLED/runs/`; the AT run folders also need their `training.log`. The baseline folder is the one passed as the first argument, and holds `DLED_NOEFS.log`.

The `avg/ckpt_best.pth` file next to the baseline is not the model that was attacked.
