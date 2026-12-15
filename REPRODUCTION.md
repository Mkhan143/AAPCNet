# AAPCNet paper reproduction: provenance and runbook

> **Availability:** This document describes the prepared local reproduction suite. Executable source files, trained checkpoints and exact splits are not yet available in this repository. Verification results refer to that local candidate, not a new reproduction of the published benchmarks.

Paper: Mukhtiar Khan, Shujun Fu and Inam Ullah, IEEE TIM 74 (2025), DOI 10.1109/TIM.2025.3550626.

## What the new archive establishes

The new ZIP has 13 files, including 12 Python files and a YAML configuration. `M_Model_Method2.py` defines a Res2Net-50 model with enhanced ASPP and asymmetric dilated branches. All nine active class ASTs match the earlier supplied `M_Model.py`. `Test_Compaire.py` imports this model and points to `Only_CVC-ClinicDB_9440_8986/16_128_M_Model_9398_8949.pth`. The filename is a provenance lead, not proof of its score or training split. Its matching architecture must be checked by strict checkpoint loading and evaluated on exact held-out samples.

`M_M0del.py` instead uses ResNet-101, transformer/attention bridge, PixelShuffle and gated attention. The active `train2.py` and `test.py` import that model. Its 1e-4/EnhancedStructureLoss YAML is not a recovered training configuration for AAPCNet. `checkpoint_epoch_9440_8986.pth` is referenced by the ResNet-101 test script and must not be relabelled AAPCNet without key/shape evidence. The older files' active EnhancedLoss is a focal + Dice + Tversky objective; it differs from the paper's focal + Tversky description (alpha .5, beta .4, gamma 2, LR .001). The new archive does not settle the discrepancy.

The preserved full model has 32,547,252 parameters. The decoder uses sequential attention, whereas the paper describes parallel SCFM. Do not silently change full-model tensor computations. The `without_dafm`, `without_scfm`, `baseline` variants are newly constructed candidates based on the paper's stated removal/replacement descriptions. Exact layer widths and operations of the historical ablations were not recovered. Their parameters and performance must not be presented as the historical Table V variants. The default full model preserves historical state dict keys.

## Table coverage

| Paper table | Jobs | Missing evidence |
|---|---|---|
| I | Kvasir, ClinicDB held-out in-domain | Exact train/test IDs, final checkpoint(s), individual vs pooled training assignment |
| II | Full Kvasir+ClinicDB -> ColonDB, ETIS, EndoScene | Combined-training checkpoint, exact data membership |
| III | ColonDB+ETIS -> ClinicDB; ColonDB -> ClinicDB | Exact source/target extent and checkpoint for each direction |
| IV | Kvasir -> PolypGen C1, C2, C6 | Kvasir source extent, centre-specific file manifests, source checkpoint |
| V | Four variants x four datasets | Original ablation implementations, checkpoints and training assignment |
| VI | Full parameter count | Other methods' original model code/configs for independent counts |

Table II ETIS mIoU 0.726 differs from Table V/Section IV-F 0.716; reference rows retain their respective printed values. The JSON manifest includes only the published AAPCNet rows; no baseline numbers have been recomputed. Published metrics are comparison targets, never used to choose a checkpoint or tune test thresholds. The paper also mentions 80/20 and 70/30 experiments without recovered exact splits or corresponding complete score records; create explicit additional jobs after locating those records. The manifest does not invent IDs or silently create new splits.

## Recover data and weights on the original research server

Search these source-derived historical names (adjust the search root to your actual storage):

```bash
find /home/datacenter/ssd2/data_khan /home/datacenter/hdd/undergraduate/khan \
  -type f \( -name '16_128_M_Model_9398_8949.pth' \
  -o -name '16_128_M_Model_01.pth' \
  -o -name 'res2net50_v1b_26w_4s-3cf99910.pth' \
  -o -name 'checkpoint_epoch_9440_8986.pth' \
  -o -name 'training_config.yaml' -o -name 'train_log.txt' \) 2>/dev/null
```

Also recover historical train/test file lists and checkpoints for external, cross-dataset, PolypGen and ablation experiments. Keep manifests and checkpoint hashes together. If the original server paths no longer exist, use the current storage paths. Do not publish raw clinical images or unreviewed absolute paths.

## First verify ClinicDB

After copying a trusted candidate checkpoint:

```bash
python scripts/inspect_checkpoint.py checkpoints/16_128_M_Model_9398_8949.pth
python test.py --images data/ClinicDB/test/images --masks data/ClinicDB/test/masks \
 --checkpoint checkpoints/16_128_M_Model_9398_8949.pth --legacy-mask \
 --device cuda:0 --save-probabilities --output runs/clinic_candidate
```

Compare the computed per-image means against Table I (Dice .940, IoU .895, recall .954, precision .935). If they differ, inspect split, preprocessing and checkpoint provenance. Do not search test thresholds or alternate checkpoints to force agreement. Historical BGR /255, OpenCV linear mask resize, sigmoid then threshold >.5 and per-image averaging are retained by `--legacy-mask` and defaults. Images and masks pair by exact stem, not independent directory order. Actual original file pairings are not known. Compatibility is not proof of provenance.

## Run suite

1. Edit `configs/paper_experiments.json`: set actual data paths under `--data-root`, fill exact counts, training subset assignments, and checkpoint filenames per job. The current paths and train assignments are candidate placeholders. Where a historical checkpoint served several jobs, point them to the same file; do not assume separately trained models. The `reference` fields are printed paper numbers; do not alter them to fit output.
2. Run `python reproduce.py --manifest configs/paper_experiments.json --mode check --jobs clinic_in_domain` with your roots. Preflight checks filename pairing, known counts, exact train/test file-byte overlap and checkpoint presence. It does not establish patient-level independence or detect re-encoded near duplicates. For direct checkpoint-only evaluation without train files use `test.py` as above.
3. Run the same command with `--mode evaluate --device cuda:0 --output runs/paper_check`. Add jobs after verifying their evidence. The suite records per-image output, checkpoint SHA256, and measured versus paper CSV. It does not overwrite previous evaluation results. All evaluation uses fixed threshold .5 and historical mask preprocessing.
4. `--mode train --allow-unverified-training --backbone-weights PATH` trains candidate jobs with historical settings, not an exact replay. Optional `--allow-candidate-ablation` enables reconstructed variants. Default config uses training Dice selection, approximate augmentations, sample-weighted means and singleton batch handling; all may differ from history. Separate independent validation selection is supported via `train.py` with actual validation directories. Use a fresh output root for each run. Do not use test data for model selection.

## Printed-equation loss option

`configs/paper_equations.json` selects the new `PaperEquationLoss` at LR .001. It uses Eqs. 19–21 (alpha .5, beta .4, gamma 2), with independent FP coefficient alpha and FN coefficient beta, and no additional Dice or boundary weighting. Focal reduction, Tversky averaging and epsilon are explicit reconstruction choices. It requires a separately supplied validation split in `train.py` by default. The full model remains the historical Res2Net implementation, not a reconstruction of the parallel SCFM equation. This is a fresh experiment, not proof of historical training equivalence. The previous `corrected` option remains a separate boundary-weighted experimental objective.

## Figures and comparative predictions

For Fig. 5 threshold curves, use continuous output from `test.py --save-probabilities`. The archived PR/ROC code binarizes predictions before curve construction; this destroys confidence rankings. New code rejects all-binary prediction sets by default, unless explicitly labelled with `--allow-binary`. New Dice curves use 101 thresholds; pooled ROC/PR use 4096 probability bins, an approximate numerical summary rather than exact archived plots. Generate PDF and 1200 DPI PNG, plus curve CSVs:

```bash
python scripts/plot_predictions.py --masks data/ClinicDB/test/masks \
 --predictions AAPCNet=runs/clinic_candidate/probabilities \
 --predictions PraNet=baseline_predictions/PraNet/ClinicDB \
 --legacy-mask --output runs/clinic_curves
```

Baseline directories are optional external inputs; exact baseline implementations/weights and prediction maps were not supplied. No baseline training is included. All prediction stems must match exactly. Gray images must represent probabilities; use NPY for full precision. Binary masks are appropriate for qualitative grids:

```bash
python scripts/qualitative.py --images data/ClinicDB/test/images \
 --masks data/ClinicDB/test/masks --predictions AAPCNet=runs/clinic_candidate/masks \
 --ids EXACT_SAMPLE_STEM --output runs/qualitative.pdf
```

Use known historical figure sample IDs and baseline masks for Figures 6–8; no arbitrary sample selection is claimed to reproduce the published figures. Historical heatmaps and exact figure inputs are not recovered. The preserved model offers its feature heatmap helper; numerical evaluation uses logits and probabilities.

## Release gates

- Strictly compatible final checkpoints and documented exact split membership for every experiment.
- Verify true training loss, augmentation versions, seed and selection protocol using experiment logs.
- Recover historical ablation source or document the replacement models as new experiments.
- Recompute scores from predictions and compare with Table I–V; reconcile the ETIS discrepancy from source evidence.
- Recover baseline predictions or their exact implementations and validate curve semantics.
- Verify software license, dataset and weight redistribution rights before GitHub publication.

No training dataset, trained AAPCNet weights or baseline outputs were supplied in the ZIP. No real benchmark score is reproduced by the included synthetic tests.

To compute comparison-table metrics from externally recovered prediction files, run `python scripts/evaluate_predictions.py --masks PATH --predictions AAPCNet=PATH --predictions PraNet=PATH --legacy-mask --output runs/comparison`. This recomputes metrics rather than copying published baseline scores. Predictions must be matched by stem. The reported baseline numbers may require their own original preprocessing and model configurations.
