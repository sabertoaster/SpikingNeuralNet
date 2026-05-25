import argparse
import os

import torch

from src.checkpoint import load_checkpoint
from src.config import load_config, resolve_device
from src.data import get_mnist_dataloaders
from src.models.spikingnn import build_spiking_net
from src.visualize.plots import (
    plot_input_image,
    visualize_all_neurons,
    visualize_neuron,
)


def main():
    parser = argparse.ArgumentParser(description="Visualize spiking activity on MNIST.")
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
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Index of the MNIST test sample to visualize.",
    )
    parser.add_argument(
        "--hidden-neuron",
        type=int,
        default=0,
        help="Hidden neuron index to visualize in layer 0.",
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

    test_dataset = test_loader.dataset
    if args.index < 0 or args.index >= len(test_dataset):
        raise IndexError("Sample index is out of range for the test dataset.")

    data, target = test_dataset[args.index]
    x = data.unsqueeze(0).to(device)
    y = int(target)

    plot_input_image(x, y)

    model.eval()
    with torch.no_grad():
        _, layers_state = model.forward_through_time(x)

    visualize_all_neurons(layers_state)
    print("A hidden neuron that looks excited:")
    visualize_neuron(layers_state, layer_idx=0, neuron_idx=args.hidden_neuron)
    print("The output neuron of the label:")
    visualize_neuron(layers_state, layer_idx=1, neuron_idx=y)


if __name__ == "__main__":
    main()
