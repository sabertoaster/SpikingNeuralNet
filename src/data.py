import os

from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms


def get_mnist_dataloaders(config, device):
    data_path = config.get("data_path", "data/mnist")
    batch_size = int(config.get("batch_size", 1000))
    num_workers = int(config.get("num_workers", 0))
    pin_memory = device.type == "cuda"

    os.makedirs(data_path, exist_ok=True)
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,), (1.0,))]
    )
    train_set = datasets.MNIST(
        data_path, train=True, transform=transform, download=True
    )
    test_set = datasets.MNIST(
        data_path, train=False, transform=transform, download=True
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader
