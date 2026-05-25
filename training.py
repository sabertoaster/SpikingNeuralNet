import argparse
import os

import torch.optim as optim

from src.checkpoint import save_checkpoint
from src.config import load_config, resolve_device
from src.data import get_mnist_dataloaders
from src.engine import run_epoch
from src.metrics import format_class_metrics
from src.models.spikingnn import build_spiking_net

NUM_CLASSES = 10


def _log_metrics(tag, epoch, total_epochs, metrics):
    accuracy = metrics["accuracy"] * 100.0
    precision = format_class_metrics(metrics["precision"])
    recall = format_class_metrics(metrics["recall"])
    print(
        f"{tag} Epoch {epoch}/{total_epochs} | loss: {metrics['loss']:.4f} | "
        f"acc: {accuracy:.2f}% | precision: {precision} | recall: {recall}"
    )


def train(config_path):
    config = load_config(config_path)
    device = resolve_device(config)

    train_loader, test_loader = get_mnist_dataloaders(config, device)
    model = build_spiking_net(config, device)

    learning_rate = float(config.get("learning_rate", 0.1))
    momentum = float(config.get("momentum", 0.5))
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)

    epochs = int(config.get("epochs", 1))
    checkpoint_interval = config.get("checkpoint_interval", 0) or 0
    checkpoint_dir = config.get("checkpoint_dir", "checkpoints")

    best_accuracy = -1.0
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, device, NUM_CLASSES, optimizer=optimizer
        )
        eval_metrics = run_epoch(model, test_loader, device, NUM_CLASSES)

        _log_metrics("Train", epoch, epochs, train_metrics)
        _log_metrics("Eval", epoch, epochs, eval_metrics)

        metrics = {"train": train_metrics, "eval": eval_metrics}

        if checkpoint_interval and epoch % checkpoint_interval == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch}.pt")
            save_checkpoint(checkpoint_path, model, optimizer, epoch, metrics)

        if eval_metrics["accuracy"] > best_accuracy:
            best_accuracy = eval_metrics["accuracy"]
            best_path = os.path.join(checkpoint_dir, "best.pt")
            save_checkpoint(best_path, model, optimizer, epoch, metrics)


def main():
    parser = argparse.ArgumentParser(description="Train the spiking SNN on MNIST.")
    parser.add_argument(
        "--config",
        default="configs/default_snn_mnist.yaml",
        help="Path to the YAML config file.",
    )
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
