import torch
import torch.nn as nn


class SmallCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # Première couche convolutive
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=3
        )

        # Deuxième couche convolutive
        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3
        )

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2)

        # Couches entièrement connectées
        self.fc1 = nn.Linear(32 * 5 * 5, 128)
        self.fc2 = nn.Linear(128, 10)

    #Retourne les activations de la couche intermédiaire de 128 neurones
    def get_activations(self, x): 
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = torch.flatten(x, start_dim=1)
        x = self.relu(self.fc1(x))
        return x
    
    #Retourne les activations de la couche intermédiaire de 128 neurones
    def forward(self, x): #Effectue une prédiction et retourne les 10 scores correspondant aux chiffres possibles
        x = self.get_activations(x)
        x = self.fc2(x)
        return x
