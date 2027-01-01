import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.d2.data import load_mnist
from src.d2.model import SmallCNN


def train(x, y, epochs=2, seed=0, trim=0.0):

    if not 0 <= trim < 1:
        raise ValueError("trim doit être compris entre 0 inclus et 1 exclu.")

    if epochs <= 0:
        raise ValueError("epochs doit être strictement positif.")

    torch.manual_seed(seed)

    # Utilisation du CPU
    device = torch.device("cpu")
    x = x.to(device=device, dtype=torch.float32)
    y = y.to(device=device, dtype=torch.long)

    # Création du modèle
    model = SmallCNN().to(device)

    # Fonction de perte individuelle
    criterion = nn.CrossEntropyLoss(reduction="none")

    # Optimiseur Adam
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    # Préparation des lots de données
    dataset = TensorDataset(x, y)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
        generator=generator
    )

    # Entraînement
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for images, labels in loader:
            optimizer.zero_grad()

            # Prédictions
            outputs = model(images)

            # Perte de chaque image
            losses = criterion(outputs, labels)

            # Trimmed loss
            if trim > 0:
                keep = max(
                    1,
                    int((1.0 - trim) * len(losses))
                )

                # Conservation des pertes les plus faibles
                selected_losses = torch.topk(
                    losses,
                    k=keep,
                    largest=False
                ).values

                loss = selected_losses.mean()
            else:
                loss = losses.mean()

            # Rétropropagation
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        print(
            f"Époque {epoch + 1}/{epochs} "
            f"- Loss : {average_loss:.4f}"
        )
    return model

#Calcule la précision du modèle sur un jeu de données
def evaluate(model, x, y):

    model.eval()
    x = x.to(dtype=torch.float32)
    y = y.to(dtype=torch.long)
    correct = 0
    total = 0

    with torch.no_grad():

        for start in range(0, len(x), 512):
            images = x[start:start + 512]
            labels = y[start:start + 512]
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total

# Calcule la perte individuelle de chaque image
def per_sample_loss(model, x, y):

    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="none")
    x = x.to(dtype=torch.float32)
    y = y.to(dtype=torch.long)
    all_losses = []

    with torch.no_grad():

        for start in range(0, len(x), 512):
            images = x[start:start + 512]
            labels = y[start:start + 512]
            outputs = model(images)
            losses = criterion(outputs, labels)
            all_losses.append(losses)

    return torch.cat(all_losses)

#Récupère les activations de la couche intermédiaire de 128 neurones.
def activations(model, x):

    model.eval()
    x = x.to(dtype=torch.float32)
    all_activations = []

    with torch.no_grad():

        for start in range(0, len(x), 512):
            images = x[start:start + 512]
            batch_activations = model.get_activations(images)
            all_activations.append(batch_activations)

    return torch.cat(all_activations)


if __name__ == "__main__":

    print("Chargement de MNIST...")
    x_train, y_train, x_test, y_test = load_mnist()
    print("Entraînement du modèle...")
    start_time = time.time()

    model = train(
        x_train,
        y_train,
        epochs=2,
        seed=0
    )

    elapsed = time.time() - start_time
    print("\nÉvaluation du modèle...")
    accuracy = evaluate(model, x_test, y_test)
    print(f"Précision (CA) : {accuracy * 100:.2f} %")
    print(f"Temps d'entraînement : {elapsed:.2f} secondes")