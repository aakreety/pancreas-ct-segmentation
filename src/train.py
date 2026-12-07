"""Train U-Net / Attention U-Net for 3D pancreas segmentation.

python -m src.train --config configs/attention_unet.yaml --data-dir /path/to/pancreasct-dataset
"""

import argparse
import json
from pathlib import Path

import torch
import yaml
from monai.losses import DiceLoss
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import PancreasScanLoader, split_dataset
from .metrics import batch_metrics
from .model import build_model


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}

    with torch.set_grad_enabled(training):
        for volumes, targets in tqdm(loader, leave=False):
            volumes, targets = volumes.to(device), targets.to(device)
            logits = model(volumes)
            loss = loss_fn(torch.sigmoid(logits), targets)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            totals["loss"] += loss.item()
            for k, v in batch_metrics(logits.detach(), targets).items():
                totals[k] += v

    return {k: v / len(loader) for k, v in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/attention_unet.yaml")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", default="runs")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running on device:", device)

    dataset = PancreasScanLoader(
        f"{args.data_dir}/images", f"{args.data_dir}/labels", spatial_size=tuple(cfg["spatial_size"])
    )
    train_set, val_set, _ = split_dataset(dataset, seed=cfg["seed"])
    print(f"Train: {len(train_set)}, Val: {len(val_set)}")

    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=4)

    model = build_model(cfg["model"], tuple(cfg["channels"]), tuple(cfg["strides"])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = DiceLoss()

    out = Path(args.out_dir) / cfg["model"]
    out.mkdir(parents=True, exist_ok=True)
    history, best_dice = [], 0.0

    for epoch in range(cfg["epochs"]):
        tr = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va = run_epoch(model, val_loader, loss_fn, device)
        history.append({"epoch": epoch + 1, "train": tr, "val": va})
        print(f"Epoch {epoch + 1}/{cfg['epochs']} train loss {tr['loss']:.4f} dice {tr['dice']:.4f} | "
              f"val dice {va['dice']:.4f} iou {va['iou']:.4f}")

        if va["dice"] > best_dice:
            best_dice = va["dice"]
            torch.save(model.state_dict(), out / "best.pth")

    json.dump(history, open(out / "history.json", "w"), indent=2)
    print(f"Best val Dice: {best_dice:.4f} -> {out / 'best.pth'}")


if __name__ == "__main__":
    main()
