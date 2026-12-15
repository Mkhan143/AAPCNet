# Prediction masks and comparison results

**Download:** Pending release; no public archive link has been supplied yet.

Proposed layout (preserve original filenames):

```text
Compared_Results/
  AAPCNet/
  ACSNet/
  DCRNet/
  EU-Net/
  MSEG/
  PraNet/
  SANet/
  SFA/
  UNet/
  UNetPlusPlus/
```

Keep each dataset in a separate subdirectory or archive and document whether predictions are binary masks, grayscale probability maps, or logits. Record the threshold and resize protocol, source of each baseline prediction, dataset split, image identifier, prediction filename, and SHA-256 checksum of each released archive. Ground-truth masks (GT) may be redistributed only where source dataset terms permit; otherwise provide dataset download instructions and a matching manifest. Do not include patient-identifying data or raw clinical images without permission.

Before release, compare prediction and ground-truth stems, verify counts, ensure no duplicate names, and recompute per-image Dice, IoU, recall and precision. Keep measured results separate from published reference values. Threshold sweeps, ROC and PR curves require appropriate continuous scores rather than already-thresholded binary masks.
