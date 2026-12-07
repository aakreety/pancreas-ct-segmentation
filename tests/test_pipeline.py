import numpy as np
import pytest
import torch
from monai.losses import DiceLoss
from torch.utils.data import DataLoader

from src.dataset import PancreasScanLoader, split_dataset
from src.metrics import batch_metrics
from src.model import build_model
from src.train import run_epoch

SIZE = (16, 32, 32)


@pytest.fixture
def fake_data(tmp_path):
    """Small random CT-like volumes (H, W, D) with a cube 'pancreas' in each mask."""
    rng = np.random.default_rng(0)
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    for i in range(6):
        vol = rng.normal(0, 300, size=(64, 64, 20)).astype(np.float32)
        mask = np.zeros_like(vol, dtype=np.uint8)
        mask[20:40, 20:40, 5:15] = 1
        np.save(tmp_path / "images" / f"{i:04d}.npy", vol)
        np.save(tmp_path / "labels" / f"{i:04d}.npy", mask)
    return tmp_path


def test_dataset_shapes_and_binary_mask(fake_data):
    ds = PancreasScanLoader(fake_data / "images", fake_data / "labels", spatial_size=SIZE)
    vol, mask = ds[0]
    assert vol.shape == (1, *SIZE) and mask.shape == (1, *SIZE)
    assert 0.0 <= float(vol.min()) and float(vol.max()) <= 1.0
    assert set(torch.unique(torch.as_tensor(mask)).tolist()) <= {0.0, 1.0}


def test_split_matches_notebook_sizes():
    train, val, test = split_dataset(list(range(82)))
    assert (len(train), len(val), len(test)) == (56, 14, 12)


@pytest.mark.parametrize("name", ["unet", "attention_unet"])
def test_models_keep_input_shape(name):
    model = build_model(name)
    out = model(torch.rand(1, 1, *SIZE))
    assert out.shape == (1, 1, *SIZE)


def test_metrics_perfect_prediction():
    target = torch.zeros(1, 1, *SIZE)
    target[..., 4:10, 8:20, 8:20] = 1
    logits = (target * 20) - 10  # sigmoid -> ~1 inside, ~0 outside
    m = batch_metrics(logits, target)
    assert m["dice"] == pytest.approx(1.0) and m["iou"] == pytest.approx(1.0)


def test_one_training_epoch_runs(fake_data):
    torch.manual_seed(0)
    ds = PancreasScanLoader(fake_data / "images", fake_data / "labels", spatial_size=SIZE)
    loader = DataLoader(ds, batch_size=2)
    model = build_model("attention_unet")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    stats = run_epoch(model, loader, DiceLoss(), torch.device("cpu"), opt)
    assert 0.0 <= stats["loss"] <= 1.0
    assert set(stats) == {"loss", "dice", "iou", "precision", "recall"}
