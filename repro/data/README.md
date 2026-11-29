# Paired image list

`paper_samples.csv` is the list of the 100 images per label (attack types E1-E4) that every one of the ten final attack runs used, so that all models are compared on identical images (paired McNemar tests).

It is produced by a seeded sample drawn once during the baseline run `20261026-001437_paper_margin` (file `samples.csv` in that run folder). It cannot be regenerated bit-for-bit from the code alone, so it is shipped here: copy it from the run folder (`cp ~/DLED/runs/20261026-001437_paper_margin/samples.csv repro/data/paper_samples.csv`) and commit it. Check: `wc -l` should give 1 header line + one row per image, and `sha256sum` is listed in the release notes.

SHA256 of paper_samples.csv: `38854794d1ee502f32ce62c57928bc9edd9c8b5d5e8a0e5e324ab3b059405a84` (100391 bytes on the VM).
