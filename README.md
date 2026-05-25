# SpikingNN

Config-driven training, evaluation, and visualization for the MNIST spiking network.

## Quickstart

Train:

```bash
python training.py --config configs/default_snn_mnist.yaml
```

Evaluate (defaults to best checkpoint):

```bash
python evaluate.py --config configs/default_snn_mnist.yaml
```

Visualize a test sample:

```bash
python visualize.py --config configs/default_snn_mnist.yaml --index 0
```

## Config Notes

- `checkpoint_interval` controls epoch-based checkpointing.
- Model settings live under `model` in the YAML config.
- If `model.layer.n_inputs` is empty, it defaults to 28*28.
