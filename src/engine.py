import torch
import torch.nn.functional as F

from src.metrics import compute_metrics, update_confusion_matrix


def run_epoch(model, loader, device, num_classes, optimizer=None):
    is_train = optimizer is not None
    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    for data, target in loader:
        data = data.to(device)
        target = target.to(device)

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            output = model(data)
            loss = F.nll_loss(output, target, reduction="sum")
            if is_train:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        total_samples += data.size(0)
        preds = output.argmax(dim=1)
        confusion = update_confusion_matrix(confusion, preds, target, num_classes)

    metrics = compute_metrics(confusion)
    metrics["loss"] = total_loss / max(1, total_samples)
    return metrics
