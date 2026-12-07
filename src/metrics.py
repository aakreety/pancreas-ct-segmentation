import torch
from monai.metrics import compute_confusion_matrix_metric, compute_iou, get_confusion_matrix
from monai.metrics.meandice import compute_dice


def batch_metrics(logits, targets, threshold=0.5):
    """Dice, IoU, precision and recall for one batch (predictions thresholded at 0.5)."""
    preds = (torch.sigmoid(logits) > threshold).float()
    conf = get_confusion_matrix(preds, targets, include_background=False)
    return {
        "dice": compute_dice(preds, targets).nanmean().item(),
        "iou": compute_iou(preds, targets).nanmean().item(),
        "precision": compute_confusion_matrix_metric("precision", conf).nanmean().item(),
        "recall": compute_confusion_matrix_metric("sensitivity", conf).nanmean().item(),
    }
