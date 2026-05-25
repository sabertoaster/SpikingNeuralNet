import copy

import torch
import yaml

DEFAULT_CONFIG = {
    "data_path": "data/mnist",
    "device": "cpu",
    "epochs": 10,
    "checkpoint_interval": 5,
    "checkpoint_dir": "checkpoints",
    "batch_size": 1000,
    "learning_rate": 0.1,
    "momentum": 0.5,
    "num_workers": 0,
    "model": {
        "n_time_steps": 128,
        "begin_eval": 0,
        "layer": {
            "n_inputs": 28 * 28,
            "n_hidden": 100,
            "decay_multiplier": 0.9,
            "threshold": 2.0,
            "penalty_threshold": 2.5,
        },
    },
}


def _deep_update(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    config = copy.deepcopy(DEFAULT_CONFIG)
    _deep_update(config, data)

    layer_cfg = config["model"]["layer"]
    n_inputs = layer_cfg.get("n_inputs")
    if n_inputs is None or n_inputs == "":
        layer_cfg["n_inputs"] = DEFAULT_CONFIG["model"]["layer"]["n_inputs"]
    else:
        layer_cfg["n_inputs"] = int(n_inputs)

    return config


def resolve_device(config):
    requested = str(config.get("device", "cpu")).lower()
    if requested.startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(requested)
        print("CUDA requested but not available. Using CPU.")
        return torch.device("cpu")
    return torch.device(requested)
