# Solar Filament Instance Segmentation (MAGFiLO 1.0 — Kaggle 2026)

End-to-end deep learning pipeline for detecting and segmenting solar filaments from full-disk H-alpha solar imagery (`2048×2048`), developed for the **Kaggle MAGFiLO 1.0 Solar Filament Segmentation** competition.

---

## Key Engineering Highlights

- **Multi-Annotator Soft-Mask Training (`MultiAnnotatorSolarDataset`):** Rather than treating conflicting annotations on the same solar image as separate hard binary targets, masks from multiple solar physicists are averaged into continuous fractional targets ($y \in \{0, 1/3, 1/2, 2/3, 1\}$) to capture boundary uncertainty.
- **Leakage-Free Root-Image Splitting:** Groups annotator records by physical source image filename prior to train/validation splitting (`565` unique training images / `142` unique validation images; `0` overlap).
- **AMP-Safe Soft BCE + Dice Loss (`SoftBCEDiceLoss`):** Computes mixed-precision forward passes while enforcing `float32` loss aggregation and empty-mask stability.
- **Post-Processing & Panoptic Quality (PQ) Pipeline:** Upsamples `1024×1024` probability maps back to native `2048×2048` resolution, applies elliptical morphological closing (`cv2.MORPH_CLOSE`), extracts connected components (`min_area=500`), and computes instance-level **Panoptic Quality (PQ)** at `IoU > 0.5`.
- **BatchNorm Running-Statistics Surgery:** Diagnosed running-statistic drift during small-batch (`batch_size=1`, gradient accumulation `8`) fine-tuning across 118 BatchNorm layers and restored baseline `running_mean`/`running_var` buffers to improve validation PQ.

---

## Experimental Results (Validation Set — 142 Unique Images)

| Configuration | Validation PQ (`IoU > 0.5`) | Delta vs. Baseline |
| :--- | :---: | :---: |
| Baseline `U-Net++` (`efficientnet-b4`, `1024×1024`) | `0.390858` | — |
| Soft-Mask Fine-Tuning (Epoch 9, updated BN stats) | `0.391480` | `+0.000621` |
| **Soft-Mask Fine-Tuning + Restored Baseline BN Stats** | **`0.392132`** | **`+0.001274`** |

---

## Repository Structure

```text
├── assets/          # Soft-mask & multi-annotator visualization samples
├── notebooks/       # Original Kaggle experimental notebook
├── src/
│   ├── dataset.py      # Root-level split & MultiAnnotatorSolarDataset
│   ├── transforms.py   # Albumentations geometric & normalization pipelines
│   ├── losses.py       # Float32-stabilized SoftBCEDiceLoss
│   ├── metrics.py      # RLE decoding, morphological instance extraction & PQ evaluation
│   ├── train.py        # Gradient-accumulated AMP fine-tuning script
│   └── bn_surgery.py   # BatchNorm running statistics inspection & restoration
└── requirements.txt