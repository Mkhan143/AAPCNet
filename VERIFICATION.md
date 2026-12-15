# Verification report

> **Availability:** The source-derived reproduction candidate is included in this repository. Original trained checkpoints and exact splits remain unavailable. Verification results concern the local candidate, not a new reproduction of the published benchmarks.

Environment: Python 3.13.5, PyTorch 2.10.0+cpu, OpenCV 4.13.0, NumPy 2.3.5, CPU.

## Results

| Check | Result |
| --- | --- |
| Unit tests | 4/4 passed |
| Model parameter count | 32,547,252 |
| 256 × 256 input, batch 1 in evaluation mode | 1 × 1 × 256 × 256 output |
| Corrected loss backward (batch 2, 32 × 32) | Finite gradients for all parameters |
| Both objective functions | Finite gradients |
| Strict load of source model state dictionary | Passed |
| Maximum absolute output difference vs supplied active model, same weights and input | 0.0 |
| Historical loss difference vs supplied active loss on tested input | 0.0 |
| One synthetic CPU training epoch with separate validation | Passed |
| Synthetic held-out evaluation and mask export | Passed |
| Single-image inference | Passed |

The source comparison temporarily bypassed the missing pretrained file in memory, with no modification of the supplied files. End-to-end tests used two synthetic 32 × 32 training images, one validation image and one test image; no benchmark accuracy or meaningful model performance is implied. GPU, upstream weight downloads, exact paper checkpoints and real datasets were not tested.

## New archive and reproduction suite verification

- All nine active class ASTs in the new `M_Model_Method2.py` match the earlier supplied `M_Model.py`.
- Strict state-dictionary load of the new archive full model into portable AAPCNet passed; max absolute prediction difference 0.0 for identical weights and a 256x256 input. Pretrained initialization bypassed only for the source equivalence test.
- Parameter count remains 32,547,252.
- Seven unit tests passed, including three candidate ablation forward passes, rejection of incompatible checkpoint and finite gradients for the printed-equation loss.
- Manifest-driven CPU evaluation passed on one synthetic held-out image and a randomly initialized full checkpoint; input training image distinct by SHA-256. Metrics CSV, binary mask and continuous NPY map created.
- Dice threshold, binned ROC, PR, qualitative PDF and external prediction metrics generated on synthetic data.
- No real data, trained checkpoint, actual historical ablation or baseline inference was tested. The training runner extension has not been exercised end to end on real data. GPU and dependency downloads unverified.

## Source release verification

All seven unit tests passed again in the local reproduction suite before publication. The Git blob hashes of the executable source files and accompanying configuration files match the prepared package. No real-data benchmark or GPU training was run.
