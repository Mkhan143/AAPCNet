# Release notes — AAPCNet portable release candidate

> **Availability:** This document describes the prepared local reproduction suite. Executable source files, trained checkpoints and exact splits are not yet available in this repository. Verification results refer to that local candidate, not a new reproduction of the published benchmarks.

## Preserved
- Active classes in the latest `M_Model.py`, extracted via Python AST so commented experiments are excluded. Res2Net active classes from `ResNetv2.py` retained. Internal parameter keys and tensor computations preserved. Optional heatmap normalization now guards against a zero maximum.
- Active `EnhancedLoss` and `FocalLossV1` extracted from `train2.py` (not the inactive alternative definitions in metrics.py); `HistoricalLoss` reproduces the original objective exactly, including its scalar focal reduction before weighting.
- State-dictionary compatibility with supplied source verified using strict loading and identical random weights. Old import and model class alias provided, but arbitrary pickled full model objects are not supported.

## New or changed behavior
- Explicit paths and devices, configurable local or upstream backbone initialization, no implicit network access.
- Strict image/mask stem pairing, nearest-neighbour mask resize and binary labels by default. BGR preprocessing retained by default. New OpenCV paired augmentations approximate the supplied augmentation family; they are not equivalent to a particular Albumentations version.
- Probability threshold for metrics corrected by default. Historical training threshold can be selected explicitly. Per-image metric aggregation is sample-weighted, instead of equal batch weighting.
- Optional separate validation; best checkpoint on validation Dice by default. Explicit training/last selection available. Scheduler uses validation loss if provided, otherwise training loss. Singleton training batches dropped. All of these choices may change training relative to the supplied implementation.
- `CorrectedFocalTversky` is an alternative objective, not a verified reconstruction of the paper. Historical settings use 1e-4, alpha .25 and beta .5; corrected settings use 1e-3, alpha .5 and beta .4. Boundary weights use factor 5 and 31×31 pooling. Do not mix results between these variants.
- New CLI, per-image metrics, binary mask output, configuration and provenance records, smoke tests, citation file and documentation. No automated clinical inference claims.

## Before publication
Retrieve trained checkpoints, exact split manifests and training logs; reproduce published tables with the corresponding code. Resolve sequential versus parallel attention description and training-loss differences using original experimental records. Verify upstream licensing, figure redistribution rights and choose the software license. No author approval of a new license is assumed. Check download links and GPU compatibility. Do not describe this package as having reproduced the published results.

## Reproduction suite extension

The newer archive is mixed-model source, not a single AAPCNet experiment. See REPRODUCTION.md. The full model stays fixed; the new ablations are candidates and require explicit opt-in. The suite evaluates actual outputs against printed targets, not fabricated scores. It includes no exact historical ablation weights, model selection records, or baseline implementation.
