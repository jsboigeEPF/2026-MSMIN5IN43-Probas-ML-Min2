import torch
from torchvision import datasets


def load_mnist(root="data"):

    # Téléchargement des données d'entraînement
    train_dataset = datasets.MNIST(
        root=root,
        train=True,
        download=True
    )

    # Téléchargement des données de test
    test_dataset = datasets.MNIST(
        root=root,
        train=False,
        download=True
    )

    # Conversion des images en tenseurs flottants et normalisation entre 0 et 1
    x_train = train_dataset.data.float().unsqueeze(1) / 255.0
    x_test = test_dataset.data.float().unsqueeze(1) / 255.0

    # Conversion des étiquettes en entiers longs
    y_train = train_dataset.targets.long()
    y_test = test_dataset.targets.long()

    return x_train, y_train, x_test, y_test