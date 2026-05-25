import argparse
import os

from src.checkpoint import load_checkpoint
from src.config import load_config, resolve_device
from src.data import get_mnist_dataloaders
from src.engine import run_epoch
from src.metrics import format_class_metrics
from src.models.spikingnn import build_spiking_net

NUM_CLASSES = 10


def main():
    parser = argparse.ArgumentParser(description="Evaluate the spiking SNN on MNIST.")
    parser.add_argument(
        "--config",
        default="configs/default_snn_mnist.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to a checkpoint. Defaults to checkpoints/best.pt.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(config)

    _, test_loader = get_mnist_dataloaders(config, device)
    model = build_spiking_net(config, device)

    checkpoint_dir = config.get("checkpoint_dir", "checkpoints")
    checkpoint_path = args.checkpoint or os.path.join(checkpoint_dir, "best.pt")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    load_checkpoint(checkpoint_path, model, device=device)

    metrics = run_epoch(model, test_loader, device, NUM_CLASSES)
    accuracy = metrics["accuracy"] * 100.0
    precision = format_class_metrics(metrics["precision"])
    recall = format_class_metrics(metrics["recall"])

    print(
        "Eval | loss: {:.4f} | acc: {:.2f}% | precision: {} | recall: {}".format(
            metrics["loss"], accuracy, precision, recall
        )
    )


if __name__ == "__main__":
    main()
