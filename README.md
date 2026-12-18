# Computer Vision-Based Surface Defect Detection for Industrial Products

Bachelor's thesis in Data Science | Vi Vu Tri Duc | University of Science and Technology of Hanoi (USTH), 2026

An industrial computer vision proof of concept for inspecting bottle surfaces. The project combines image-level binary classification with pixel-level defect localization, using supervised learning on the bottle category of MVTec AD.

## System overview

```mermaid
flowchart LR
    A[Bottle image] --> B[224 x 224 preprocessing]
    A --> C[256 x 256 preprocessing]
    B --> D[MobileNetV2]
    C --> E[U-Net with ResNet18 encoder]
    D --> F[Good or defect]
    E --> G[Binary mask and heatmap]
    F --> H[Streamlit demo]
    G --> H
```

The two models are independent inspection modules, not a validated sequential production pipeline.

| | Model 1 — Classification | Model 2 — Segmentation |
|---|---|---|
| Architecture | MobileNetV2 | U-Net / ResNet18 |
| Input | RGB, 224 × 224 | RGB, 256 × 256 |
| Output | Good / defect probability | Pixel-level defect probability |
| Initialization | ImageNet pretrained | ImageNet pretrained encoder |
| Parameters | 2,225,153 | 14,328,209 |
| Main training setup | Adam, BCE, 10 epochs | Adam, BCE + Dice, 20 epochs |

## Dataset and experimental protocol

MVTec AD — bottle category. Defects include broken_large, broken_small and contamination.

| Task | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Classification | 194 | 42 | 44 | 280 |
| Segmentation | 246 | 23 | 23 | 292 |

The thesis uses custom supervised splits rather than the official unsupervised MVTec AD benchmark protocol. The two tasks use different splits; the results cannot be interpreted as an end-to-end pipeline benchmark. The original classification subset contains 12 fewer images than the segmentation dataset. Its exact split manifest should be recovered before claiming reproducibility.

## Reported experimental results

These figures come from the original thesis notebooks and report. They have not been re-measured using the local demo checkpoints.

### Binary classification

| Accuracy | Precision | Recall | F1-score |
|---:|---:|---:|---:|
| 95.45% | 100.00% | 80.00% | 88.89% |

Confusion matrix (positive class = defect): TN = 34, FP = 0, FN = 2, TP = 8. All four investigated settings (baseline, augmentation, weighted sampling, and focal loss) produced identical final predictions. The simpler baseline was retained.

### Defect segmentation

| Configuration | Epochs | Global Dice | Global IoU |
|---|---:|---:|---:|
| Pretrained, BCE + Dice | 20 | 0.7982 | 0.6642 |
| Pretrained, BCE | 10 | 0.7724 | 0.6292 |
| Pretrained, BCE + Dice | 10 | 0.5717 | 0.4003 |
| Random initialization, BCE | 10 | 0.0327 | 0.0166 |
| Main model, threshold 0.1 | 20 | 0.8022 | 0.6697 |

Threshold 0.1 was selected using validation data in the thesis. The demo retains its original adjustable threshold (default 0.5); select 0.1 for comparison with the threshold-tuning experiment if the corresponding checkpoint has been verified. Global Dice and IoU here aggregate foreground pixels across the test set. They are different from the per-image / per-batch metrics also present in the notebooks.

## Local demonstration

The Streamlit prototype accepts a bottle image and displays classification scores, a predicted mask, an overlay, a probability heatmap and the estimated fraction of image pixels occupied by the mask.

```bash
git clone https://github.com/Ducy1516/industrial-surface-defect-detection.git
cd industrial-surface-defect-detection
python -m venv .venv
```

Activate the virtual environment using `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on Linux/macOS.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The demo requires both local checkpoints:

```text
weights/
├── model1_mobilenetv2_best.pth
└── model2_unet_resnet18_best.pth
```

The weights and original dataset are not included in the Git repository. Obtain authorized weights from the author or reproduce the training experiments with appropriately licensed data. Only load trusted checkpoints. The local checkpoint filenames are known, but their correspondence to the final thesis runs has not yet been verified.

The dependency list is a starting point for the demo; a fully tested environment lockfile is not yet available.

## Research notebooks

| Notebook | Purpose |
|---|---|
| [02_DataLoader.ipynb](notebooks/02_DataLoader.ipynb) | Dataset loading and exploratory analysis |
| [03b_Model_1_MobileNetV2.ipynb](notebooks/03b_Model_1_MobileNetV2.ipynb) | Binary classification, training experiments and error analysis |
| [03c_Model2_UnetResNet18.ipynb](notebooks/03c_Model2_UnetResNet18.ipynb) | Segmentation, ablation studies and threshold optimization |

The notebooks preserve the thesis research workflow in Google Colab. Update their dataset and checkpoint paths before rerunning. Additional training/analysis dependencies include pandas, matplotlib, scikit-learn, tqdm and Jupyter. The segmentation notebook used albumentations 1.4.7 and segmentation-models-pytorch 0.3.3.

## Limitations and future work

- Small test sets and a single product category limit generalizability.
- Small or subtle defects may be missed by classification.
- Irregular defects and contamination remain challenging for segmentation.
- Pixel-level scores and model confidence are not calibrated production acceptance criteria.
- The demo is a research prototype, not a production-validated quality control system.
- Future work includes common held-out evaluation, reproducible split manifests, additional product categories, robust imaging conditions, and real-time production-line testing.

## References

- Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.
- Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018.
- Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.

Dataset rights and third-party licenses remain with their respective owners.
## Demo Preview

### Model 1 — Binary Classification

![Classification Demo](assets/classification_demo.jpg)

### Model 2 — Defect Segmentation

![Segmentation Demo](assets/segmentation_demo.jpg)