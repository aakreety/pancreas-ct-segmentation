# Pancreas Segmentation on 3D CT Scans

[![tests](https://github.com/aakreety/pancreas-ct-segmentation/actions/workflows/tests.yml/badge.svg)](https://github.com/aakreety/pancreas-ct-segmentation/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-MONAI-EE4C2C)
![Task](https://img.shields.io/badge/task-3D%20segmentation-green)

![Test prediction](docs/test_prediction.png)
*A held-out test case: input CT slice, ground-truth pancreas mask and the Attention U-Net prediction.*

3D segmentation of the pancreas in abdominal CT volumes using **Attention U-Net** and **U-Net**
(PyTorch + MONAI). The pancreas is a small, low-contrast organ, so it is one of the harder
targets in medical image segmentation.

## Results

Two Attention U-Net experiments (see `notebooks/`):

| Experiment | Input (D×H×W) | Encoder | Split | Dice | IoU |
|---|---|---|---|---|---|
| 01 baseline | 10×128×128 | 4 levels, stride 1 | train/test | 0.30 (test, final epoch) | 0.18 (test, final epoch) |
| 02 improved | 32×128×128 | 3 levels, stride 2 | train/val/test | **0.55 (held-out test)** | 0.41 (best val) |

What changed between the two runs:
- more depth slices per volume (10 → 32), so the model sees more of the organ in 3D
- strided downsampling (stride 2) for a larger receptive field
- a separate validation set for checkpoint selection, with the test set used only once at the end
- a higher learning rate (1e-4 → 2e-4)

Training curves for experiment 02:

![Training curves](docs/training_curves.png)

The model only starts learning after about 30 epochs, because the pancreas is a very small part
of each volume. Train Dice keeps rising to about 0.85 while validation levels off around 0.55,
so the next improvement should target overfitting, for example with augmentation or more data.

## Dataset

[Pancreas-CT (Kaggle: tahsin/pancreasct-dataset)](https://www.kaggle.com/datasets/tahsin/pancreasct-dataset):
82 contrast-enhanced abdominal CT volumes with pancreas masks, stored as `.npy` files of shape (512, 512, D).
It is derived from the NIH Pancreas-CT collection on The Cancer Imaging Archive.

**No CT data is included in this repository.** Download it yourself:

```python
import kagglehub
path = kagglehub.dataset_download("tahsin/pancreasct-dataset")
```

## Pipeline

1. Load each volume and transpose from (H, W, D) to (D, H, W)
2. Min-max normalize the intensities to [0, 1]
3. Resize to 32×128×128 (nearest-neighbour for masks, so they stay binary)
4. Split: 15% test, then 20% of the remainder for validation (56 / 14 / 12)
5. Train with Dice loss and Adam; keep the checkpoint with the best validation Dice
6. Evaluate Dice, IoU, precision and recall on the test set

## Usage

```bash
pip install -r requirements.txt

# train
python -m src.train --config configs/attention_unet.yaml --data-dir /path/to/pancreasct-dataset
python -m src.train --config configs/unet.yaml --data-dir /path/to/pancreasct-dataset

# evaluate on the held-out test split
python -m src.evaluate --config configs/attention_unet.yaml --data-dir /path/to/pancreasct-dataset \
    --checkpoint runs/attention_unet/best.pth
```

Training was done on a GPU (Kaggle). Each epoch takes about 1 minute at 32×128×128.

## Tests

```bash
pip install pytest && pytest -q
```

The tests run on small synthetic volumes, so they don't need the dataset. They check loading,
shapes, mask binarization, the split sizes, the forward pass of both models, the metrics,
and one training epoch.

## Structure

```
configs/     model and training settings
notebooks/   original experiment notebooks with outputs
src/
  dataset.py   PancreasScanLoader + train/val/test split
  model.py     U-Net / Attention U-Net
  metrics.py   Dice, IoU, precision, recall
  train.py     training loop with checkpointing
  evaluate.py  test-set evaluation
tests/
```

## Next steps

- Run the U-Net vs Attention U-Net comparison with `configs/unet.yaml`, using the same split
- Use patch-based training at full resolution instead of downsampling to 128×128
- Use a combined Dice + BCE loss for the class imbalance
