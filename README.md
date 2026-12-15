# Attention-Guided Asymmetric Multiscale Polyp Segmentation Network (AAPCNet)

<p align="center">
  <strong>IEEE Transactions on Instrumentation and Measurement (2025)</strong>
</p>

<p align="center">
  <a href="https://github.com/Mkhan143">Mukhtiar Khan</a><sup>1</sup>,
  Shujun Fu<sup>1,*</sup>, and Inam Ullah<sup>2,*</sup>
</p>

<p align="center">
  <sup>1</sup> School of Mathematics, Shandong University, Jinan, China<br>
  <sup>2</sup> School of Computer Science and Technology, Shandong Jianzhu University, Jinan, China<br>
  <sup>*</sup> Corresponding authors
</p>

<p align="center">
  <a href="https://doi.org/10.1109/TIM.2025.3550626">Paper</a> &nbsp; | &nbsp;
  <a href="#overview">Overview</a> &nbsp; | &nbsp;
  <a href="#architecture">Architecture</a> &nbsp; | &nbsp;
  <a href="#datasets">Datasets</a> &nbsp; | &nbsp;
  <a href="#experimental-protocols">Splits</a> &nbsp; | &nbsp;
  <a href="#performance">Performance</a> &nbsp; | &nbsp;
  <a href="#installation">Installation</a> &nbsp; | &nbsp;
  <a href="#getting-started">Getting started</a> &nbsp; | &nbsp;
  <a href="#citation">BibTeX</a> ·
  <a href="#related-publications">Related publications</a>
</p>

> **Publication:** IEEE Transactions on Instrumentation and Measurement, vol. 74, Article 5023015, 2025. Published March 14, 2025.
>
> **Code release:** The runnable AAPCNet reproduction candidate is available in this repository. The active Res2Net-based source architecture is preserved, including the historical parameter names (32,547,252 parameters). The historical source differs from parts of the paper; original trained checkpoints, exact split manifests and authenticated ablation implementations remain unavailable. Published benchmark scores have not yet been independently reproduced.

## Overview

AAPCNet is a CNN-based encoder–decoder for pixel-level polyp segmentation in colonoscopy images. It addresses variations in polyp size and shape, ambiguous boundaries and multilevel feature integration. It combines a Res2Net-50 backbone, a multiscale context module and a progressive attention-guided decoder. The study evaluates six named benchmarks, including multicentre PolypGen data, and reports 32.55 million model parameters.

## Architecture

The overall AAPCNet architecture combines a Res2Net-50 encoder, a DAFM bottleneck and progressive SCFM–residual refinement in the decoder. See Fig. 2 of the [published paper](https://doi.org/10.1109/TIM.2025.3550626).

<p align="center">
  <img src="fu2-3550626-large.gif" alt="Overall architecture of AAPCNet" width="100%">
</p>

<p align="center"><em>Overall architecture of AAPCNet.</em></p>

| Component | Function |
| --- | --- |
| Res2Net-50 encoder | Bottle2neck split-aggregation extracts hierarchical features. |
| Deep Aggregation and Fusion Module (DAFM) | Asymmetric dilated convolution, atrous convolution and global pooling capture multiscale context and mitigate gridding artifacts. |
| Spatial Contextual Fusion Module (SCFM) | Parallel channel and spatial attention refine features and suppress irrelevant background information. |
| Progressive decoder | Bilinear upsampling, skip concatenation and SCFM–residual block–SCFM refinement progressively recover spatial detail. |
| Prediction head | 1 × 1 convolution followed by sigmoid produces a polyp probability map. |

DAFM includes asymmetric dilation pairs (1,1), (2,3), (3,6), (4,9), atrous rates 6, 12 and 18, and a pooled context branch. The branches are fused by concatenation and 1 × 1 convolution. SCFM combines channel-refined and spatially refined features by elementwise summation. The training objective combines focal and Tversky losses (Eq. 21).

## Datasets

| Dataset | Images described in the study | Data access |
| --- | ---: | --- |
| Kvasir-SEG (Kvasir) | 1,000 | [Simula official dataset](https://datasets.simula.no/kvasir-seg/) |
| CVC-ClinicDB (CVC-612) | 612 | [Grand Challenge](https://polyp.grand-challenge.org/CVCClinicDB/) · [PraNet benchmark](https://github.com/DengPingFan/PraNet) |
| CVC-ColonDB | 380 | [PraNet benchmark](https://github.com/DengPingFan/PraNet) · [Kaggle mirror](https://www.kaggle.com/datasets/longvil/cvc-colondb) |
| ETIS-LaribPolypDB | 196 | [PraNet benchmark](https://github.com/DengPingFan/PraNet) · [Kaggle mirror](https://www.kaggle.com/datasets/nguyenvoquocduong/etis-laribpolypdb) |
| EndoScene (CVC-300 test subset) | 60 | [EndoScene reference paper](https://doi.org/10.1155/2017/4037190) · [PraNet benchmark](https://github.com/DengPingFan/PraNet) |
| PolypGen | 1,537 single images in the described dataset | [Official Synapse dataset](https://doi.org/10.7303/syn26376615) · [Scientific Data paper](https://doi.org/10.1038/s41597-023-01981-y) |

Counts refer to the benchmark variants described in the AAPCNet publication. PolypGen Table IV covers centres C1, C2 and C6; 1,537 describes the broader single-image collection, not the exact evaluated count. PraNet links provide an established benchmark distribution and Kaggle links are secondary mirrors. Dataset providers' access, licensing and citation requirements apply. Raw clinical data are not redistributed here.

## Experimental protocols

The paper follows the PraNet training protocol and reports the following configurations (Sections IV-B, IV-D and IV-F).

| Experiment | Training | Testing |
| --- | --- | --- |
| In-domain learning | 90% of Kvasir and CVC-ClinicDB | Remaining 10% |
| Training-ratio sensitivity | 80% or 70% | Remaining 20% or 30% |
| Unseen-dataset generalization (Table II) | Entire Kvasir and CVC-ClinicDB, as described in Section IV-F | ETIS-Larib (196), CVC-ColonDB (380), EndoScene (60) |
| Cross-dataset transfer (Table III) | CVC-ColonDB + ETIS-Larib | CVC-ClinicDB |
| Cross-dataset transfer (Table III) | CVC-ColonDB | CVC-ClinicDB |
| Multicentre transfer (Table IV) | Kvasir | PolypGen C1, C2, C6 |

The public PraNet benchmark documents 100 Kvasir and 62 CVC-ClinicDB test images in its 90/10 configuration. These are reference benchmark counts, not verified AAPCNet file assignments. The paper does not specify exact image identifiers, random seeds, separate validation assignments or patient-level separation sufficiently to reproduce those partitions from the text alone. Exact split manifests and preparation scripts will be added if available with the implementation.

## Training configuration

Published settings (Section IV-A):

| Setting | Configuration |
| --- | --- |
| Framework | PyTorch 1.11.0 |
| GPU | NVIDIA GeForce RTX 3090, 24 GB |
| Driver / NVIDIA-SMI | 560.35.03 |
| System-reported CUDA | 12.6 |
| Image and mask size | 256 × 256 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 16 |
| Maximum epochs | 128 |
| Loss | Weighted focal + Tversky |
| Reported loss hyperparameters | α = 0.5, β = 0.4, γ = 2 |

Reported augmentation includes cropping, flipping, dropout, rotation, brightness adjustment, Gaussian noise and contrast adjustment. The [release notes](RELEASE_NOTES.md) describe the available source-derived loss and preprocessing options; exact historical augmentation settings remain unverified. System-reported CUDA is not necessarily the runtime bundled with the PyTorch wheel.

## Performance

Results transcribed from the published tables. All metrics are fractions; higher values indicate better performance.

### In-domain evaluation (Table I)

| Dataset | mDice ↑ | mIoU ↑ | Recall ↑ | Precision ↑ |
| --- | ---: | ---: | ---: | ---: |
| Kvasir | 0.927 | 0.877 | 0.932 | 0.932 |
| CVC-ClinicDB | 0.940 | 0.895 | 0.954 | 0.935 |

### Unseen-dataset generalization (Table II)

| Dataset | mDice ↑ | mIoU ↑ | Recall ↑ | Precision ↑ |
| --- | ---: | ---: | ---: | ---: |
| ETIS-Larib | 0.798 | 0.726† | 0.892 | 0.758 |
| CVC-ColonDB | 0.793 | 0.713 | 0.829 | 0.818 |
| EndoScene | 0.901 | 0.821 | 0.951 | 0.853 |

† Table II reports ETIS-Larib mIoU as 0.726; Section IV-F and Table V report 0.716. Both published values are retained in their respective contexts pending verification against the experimental records.

### Cross-dataset evaluation (Table III)

| Training | Testing | mDice ↑ | mIoU ↑ | Recall ↑ | Precision ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| CVC-ColonDB + ETIS-Larib | CVC-ClinicDB | 0.821 | 0.741 | 0.851 | 0.855 |
| CVC-ColonDB | CVC-ClinicDB | 0.771 | 0.690 | 0.843 | 0.804 |

### Multicentre PolypGen evaluation (Table IV)

Models are trained on Kvasir.

| Centre | mDice ↑ | mIoU ↑ | Recall ↑ | Precision ↑ |
| --- | ---: | ---: | ---: | ---: |
| C1 | 0.840 | 0.771 | 0.882 | 0.835 |
| C2 | 0.781 | 0.713 | 0.875 | 0.784 |
| C6 | 0.802 | 0.739 | 0.840 | 0.829 |

### Ablation study (Table V)

Mean Dice / mean IoU.

| Dataset | Baseline | Without DAFM | Without SCFM | Full AAPCNet |
| --- | --- | --- | --- | --- |
| Kvasir | 0.899 / 0.845 | 0.909 / 0.859 | 0.911 / 0.855 | **0.927 / 0.877** |
| CVC-ClinicDB | 0.930 / 0.880 | 0.920 / 0.881 | 0.929 / 0.878 | **0.940 / 0.895** |
| CVC-ColonDB | 0.743 / 0.675 | 0.754 / 0.680 | 0.779 / 0.701 | **0.793 / 0.713** |
| ETIS-Larib | 0.718 / 0.649 | 0.757 / 0.681 | 0.724 / 0.635 | **0.798 / 0.716** |

### Computational efficiency (Table VI)

| Model | Parameters (M) |
| --- | ---: |
| U-Net | 17.3 |
| PraNet | 32.56 |
| HarDNet | 33.34 |
| TransUNet | 105.5 |
| DoubleUNet | 144.1 |
| AAPCNet | 32.55 |

AAPCNet compares favourably with the reported CNN-based methods and is competitive with selected transformer-based networks; it does not lead every metric. Parameter count is not a measured inference-speed or memory benchmark. Reflections, bubbles and very small low-contrast polyps remain challenging (Fig. 8).

## Prediction masks and comparative results

The saved polyp segmentation predictions of AAPCNet and nine comparative models can be downloaded from the following archive:

**[Download AAPCNet and all comparative model prediction masks (Google Drive)](https://drive.google.com/file/d/1p7kJzzbXyAvK-wKSxNNboJJj7avkFqMO/view?usp=sharing)**

Included methods: **AAPCNet (ours)**, ACSNet, DCRNet, EU-Net, MSEG, PraNet, SANet, SFA, UNet (U-Net), and UNetPlusPlus (U-Net++).

These prediction masks are provided for comparative evaluation, computation of segmentation metrics and qualitative visualization. See [results/README.md](results/README.md) for the archive organization and evaluation notes. Ground-truth masks remain subject to the respective dataset providers' terms. Saved binary masks support thresholded segmentation metrics; full ROC and precision–recall curves require continuous prediction scores. The archive is shared publicly according to the authors; its contents and download permissions have not been independently verified.

See the [reproduction guide](REPRODUCTION.md), [local verification report](VERIFICATION.md), [release notes](RELEASE_NOTES.md) and [candidate experiment manifest](configs/paper_experiments.json). The executable source files are included in this repository.

## Requirements

Install a platform-appropriate PyTorch build (CPU or CUDA) and the dependencies in [requirements.txt](requirements.txt). The current release was exercised on Python 3.13.5 and PyTorch 2.10.0+cpu. See [VERIFICATION.md](VERIFICATION.md) for details. These are dependency ranges rather than an exact historical lockfile. The original paper reports PyTorch 1.11.0.

## Installation

```bash
git clone https://github.com/Mkhan143/AAPCNet.git
cd AAPCNet
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Select the appropriate [PyTorch wheel](https://pytorch.org/get-started/locally/) for your hardware. On Windows use the corresponding virtual environment activation command. No pretrained file is required for the unit tests.

## Getting started

### Python API

```python
import torch
from models import AAPCNet

model = AAPCNet().eval()
with torch.inference_mode():
    logits = model(torch.rand(1, 3, 256, 256))
    probabilities = logits.sigmoid()
```

This is an API check using random weights; load a trained checkpoint for meaningful inference.

### Training

Prepare matching image/mask folders with the actual study partitions (see [splits/README.md](splits/README.md)). The source-derived historical configuration preserves the original active loss and metric conventions, while the corrected and paper-equation configurations are distinct, unverified experimental options. The new data augmentation pipeline is not a bitwise historical replay.

```bash
python scripts/download_weights.py --output-dir checkpoints

python train.py --config configs/historical.json --train-images data/Kvasir/train/images --train-masks data/Kvasir/train/masks --backbone-weights checkpoints/res2net50_v1b_26w_4s-3cf99910.pth --device cuda:0 --output runs/kvasir_historical
```

The downloaded checkpoint is the upstream ImageNet Res2Net backbone, not trained AAPCNet weights. The upstream download has not been verified here. Use a valid independent validation set for configurations with validation-based model selection.

### Evaluation and inference

```bash
python test.py --images data/Kvasir/test/images --masks data/Kvasir/test/masks --checkpoint runs/kvasir_historical/best.pth --legacy-mask --save-probabilities --device cuda:0 --output runs/kvasir_test

python inference.py --image sample.jpg --checkpoint runs/kvasir_historical/best.pth --output prediction.png
```

Evaluation writes masks, per-image metrics, and a summary. Use the original trained checkpoints and exact preprocessing to compare against published results.

### Reproduce experiments

```bash
python reproduce.py --manifest configs/paper_experiments.json --data-root data --checkpoint-root checkpoints --mode check
```

See [REPRODUCTION.md](REPRODUCTION.md) for checkpoint evaluation, candidate retraining, ablation limitations, and comparative mask evaluation. Reconstructed ablations require explicit opt-in. Published scores are references, not newly computed results.

## Source code

| File | Purpose |
| --- | --- |
| [models/aapcnet.py](models/aapcnet.py) | AAPCNet model and candidate ablations |
| [models/res2net.py](models/res2net.py) | Res2Net-50 backbone |
| [train.py](train.py) | Training and optional validation |
| [test.py](test.py) | Checkpoint evaluation |
| [inference.py](inference.py) | Single-image prediction |
| [reproduce.py](reproduce.py) | Manifest-driven reproduction |
| [data.py](data.py), [losses.py](losses.py), [metrics.py](metrics.py) | Data, objectives and metrics |
| [scripts/](scripts/) | Checkpoint inspection, prediction metrics and figures |
| [tests/](tests/) | Automated CPU tests |

## Code and model availability

- [x] Published paper, architecture, dataset links and citation
- [x] Source-derived implementation and dependency guide
- [x] Training, evaluation, inference and reproduction scripts
- [x] Automated tests and comparison prediction download link
- [ ] Exact published dataset split manifests
- [ ] Original trained AAPCNet checkpoints
- [ ] Verified reproduction of published numerical results

The seven local CPU tests passed; no real benchmark retraining or reproduction is claimed. Use for research only, not clinical diagnosis.

## Acknowledgements

We thank the developers of [Res2Net](https://github.com/Res2Net/Res2Net-PretrainedModels), [PraNet](https://github.com/DengPingFan/PraNet), [TransUNet](https://github.com/Beckschen/TransUNet) and [PyTorch](https://pytorch.org/) for their contributions to open research and software. We acknowledge the researchers, clinicians and annotators responsible for Kvasir-SEG, CVC-ClinicDB, CVC-ColonDB, ETIS-Larib, EndoScene and PolypGen.

As reported in the paper, this work received support in part from the National Natural Science Foundation of China (12071263, 11971269, 12171285, 12371492), Young Taishan Scholars Program (TSQN202211321), Distinguished Taishan Scholars Program (TSTP20231251), and Innovation Ability Improvement Project of Science and Technology-Based Small and Medium-sized Enterprises in Shandong Province (2022TSGC2072).

## License

Code licensing will be specified with the implementation. Dataset terms and publisher copyright apply independently. The publisher's full PDF is not redistributed here. The architecture figure is provided for research reference; applicable copyright and reuse terms remain in effect.

## Citation

If you use AAPCNet in your research, please cite:

```bibtex
@article{khan2025aapcnet,
  author  = {Khan, Mukhtiar and Fu, Shujun and Ullah, Inam},
  title   = {Attention-Guided Asymmetric Multiscale Polyp Segmentation Network},
  journal = {IEEE Transactions on Instrumentation and Measurement},
  year    = {2025},
  volume  = {74},
  pages   = {1--15},
  doi     = {10.1109/TIM.2025.3550626},
  note    = {Article 5023015}
}
```

## Related publications

Explore our related polyp segmentation research:

### ADPNet

**ADPNet: Attention-Driven Dual-Path Network for automated polyp segmentation in colonoscopy**

Mukhtiar Khan, Inam Ullah, Nadeem Khan, Sumaira Hussain, and Muhammad Ilyas Khattak. *Image and Vision Computing*, vol. 162, article 105648 (2025).

[Paper / DOI](https://doi.org/10.1016/j.imavis.2025.105648) · [Source code and results](https://github.com/Mkhan143/ADPNet)

#### BibTeX citation for ADPNet

```bibtex
@article{khan2025adpnet,
  author  = {Khan, Mukhtiar and Ullah, Inam and Khan, Nadeem and Hussain, Sumaira and Khattak, Muhammad Ilyas},
  title   = {{ADPNet}: Attention-Driven Dual-Path Network for automated polyp segmentation in colonoscopy},
  journal = {Image and Vision Computing},
  volume  = {162},
  pages   = {105648},
  year    = {2025},
  doi     = {10.1016/j.imavis.2025.105648}
}
```

## Contact

Questions about the method or code release may be posted in the [Issues](https://github.com/Mkhan143/AAPCNet/issues) section.
