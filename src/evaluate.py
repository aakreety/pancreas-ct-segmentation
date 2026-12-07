"""Evaluate a saved checkpoint on the held-out test split.

python -m src.evaluate --config configs/attention_unet.yaml --data-dir ... --checkpoint runs/attention_unet/best.pth
"""

import argparse
import json

import torch
import yaml
from torch.utils.data import DataLoader

from .dataset import PancreasScanLoader, split_dataset
from .metrics import batch_metrics
from .model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/attention_unet.yaml")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = PancreasScanLoader(
        f"{args.data_dir}/images", f"{args.data_dir}/labels", spatial_size=tuple(cfg["spatial_size"])
    )
    _, _, test_set = split_dataset(dataset, seed=cfg["seed"])  # same seed -> same test split as training
    loader = DataLoader(test_set, batch_size=1)

    model = build_model(cfg["model"], tuple(cfg["channels"]), tuple(cfg["strides"])).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    totals = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}
    with torch.no_grad():
        for volumes, targets in loader:
            for k, v in batch_metrics(model(volumes.to(device)), targets.to(device)).items():
                totals[k] += v

    results = {k: round(v / len(loader), 4) for k, v in totals.items()}
    print(json.dumps({"model": cfg["model"], "test_cases": len(test_set), **results}, indent=2))


if __name__ == "__main__":
    main()
