import torch


def update_confusion_matrix(confusion, preds, targets, num_classes):
    preds = preds.view(-1).to("cpu")
    targets = targets.view(-1).to("cpu")
    indices = targets * num_classes + preds
    counts = torch.bincount(indices, minlength=num_classes * num_classes)
    confusion += counts.view(num_classes, num_classes)
    return confusion


def compute_metrics(confusion):
    confusion = confusion.float()
    correct = torch.diag(confusion).sum()
    total = confusion.sum().clamp(min=1.0)
    accuracy = (correct / total).item()

    col_sum = confusion.sum(dim=0)
    row_sum = confusion.sum(dim=1)
    precision = torch.where(
        col_sum > 0, torch.diag(confusion) / col_sum, torch.zeros_like(col_sum)
    )
    recall = torch.where(
        row_sum > 0, torch.diag(confusion) / row_sum, torch.zeros_like(row_sum)
    )

    return {
        "accuracy": accuracy,
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "support": row_sum.tolist(),
    }


def format_class_metrics(values, digits=3):
    return "[" + ", ".join(f"{v:.{digits}f}" for v in values) + "]"
