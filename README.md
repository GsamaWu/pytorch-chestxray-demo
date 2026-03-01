# PyTorch Chest X-ray Classification Demo (Pneumonia vs Normal)

This repository provides a clean and reproducible PyTorch training pipeline for medical image classification using the Chest X-Ray Pneumonia dataset.

## Features

- ResNet18 (pretrained) fine-tuning
- Reproducible training (seed control, deterministic settings)
- Validation and test evaluation (AUC and Accuracy)
- Best checkpoint saving (`best_model.pt`)
- CPU/GPU device control via `--device`

---

## Dataset

This project expects the Kaggle **Chest X-Ray Images (Pneumonia)** dataset with the following folder structure:

```
chest_xray/
  train/
    NORMAL/
    PNEUMONIA/
  val/
    NORMAL/
    PNEUMONIA/
  test/
    NORMAL/
    PNEUMONIA/
```

Download the dataset locally and pass the path via `--data_dir`.

Kaggle dataset link:
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Training

### CPU Mode

```bash
python -m src.train --data_dir "/path/to/chest_xray" --epochs 3 --device cpu
```

### GPU Mode

```bash
python -m src.train --data_dir "/path/to/chest_xray" --epochs 3 --device cuda
```

---

## Results (1 Epoch, CPU)

Device: CPU  
Model: ResNet18 (pretrained)  
Task: Binary classification (NORMAL vs PNEUMONIA)

Validation:
- AUC: 1.0000
- Accuracy: 0.9375

Test:
- AUC: 0.9309
- Accuracy: 0.8205

Note: Results obtained with 1 training epoch for demonstration purposes.

---

## Notes on RTX 50-series GPUs (sm_120)

On Windows, the official PyTorch wheels may not yet include CUDA kernels for `sm_120` (e.g., RTX 5080).  
If you encounter a compatibility warning, run with `--device cpu` or use a PyTorch build that supports `sm_120`.

---

## Reproducibility

- Fixed random seeds
- Deterministic training where possible
- Modular project structure (`src/`)

---

## Disclaimer

This repository is intended for research demonstration purposes only and is not a medical diagnostic tool.