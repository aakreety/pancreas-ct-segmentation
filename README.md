# Pancreas Segmentation on 3D CT Scans

[![tests](https://github.com/aakreety/pancreas-ct-segmentation/actions/workflows/tests.yml/badge.svg)](https://github.com/aakreety/pancreas-ct-segmentation/actions/workflows/tests.yml)

3D pancreas segmentation in abdominal CT using Attention U-Net and U-Net (PyTorch + MONAI).

![Test prediction](docs/test_prediction.png)

## Results
| Run | Input | Test Dice |
|---|---|---|
| Baseline Attention U-Net | 10×128×128 | 0.30 |
| Improved Attention U-Net | 32×128×128, strided, val-based checkpoint | **0.55** |

![Training curves](docs/training_curves.png)

Train Dice keeps rising while validation Dice levels off, so the next step is reducing overfitting.

## Data
[Pancreas-CT on Kaggle](https://www.kaggle.com/datasets/tahsin/pancreasct-dataset): 82 CT volumes. Not included in this repo.

## Run
```bash
pip install -r requirements.txt
python -m src.train --config configs/attention_unet.yaml --data-dir <dataset>
python -m src.train --config configs/unet.yaml --data-dir <dataset>
python -m src.evaluate --config configs/attention_unet.yaml --data-dir <dataset> --checkpoint runs/attention_unet/best.pth
```

The original experiments are in `notebooks/`. `pytest -q` runs the tests on synthetic volumes.

**Stack:** Python, PyTorch, MONAI, pytest
