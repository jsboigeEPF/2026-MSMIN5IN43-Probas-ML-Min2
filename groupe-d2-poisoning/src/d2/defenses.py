"""Défenses contre l'empoisonnement de données (rôle C).

Trois défenses, trois idées :
- loss_filter           : les images empoisonnées ont une perte anormalement forte ;
- trimmed loss          : ne jamais apprendre des images trop dures (train(trim=...)) ;
- activation_clustering : dans une classe, les images empoisonnées activent
                          le réseau autrement que les vraies.

Les seuils (5 %, 10 %, 35 %) sont fixés à l'avance, jamais réglés sur le jeu de test.
"""

import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.d2.train import activations, per_sample_loss, train

DEFENSES = ("none", "loss_filter", "trimmed_loss", "activation_clustering")


def loss_filter(model, x, y, frac=0.05):
    """Renvoie les indices des frac x N images ayant la plus forte perte."""

    if not 0 <= frac < 1:
        raise ValueError("frac doit être compris entre 0 inclus et 1 exclu.")

    n_suspects = round(frac * len(x))
    losses = per_sample_loss(model, x, y)

    return torch.topk(losses, k=n_suspects).indices.sort().values


def activation_clustering(model, x, y, n_components=10, max_share=0.35, seed=0):
    """Version simplifiée de Chen et al. (2018).

    Pour chaque classe : activations (128) -> ACP -> KMeans à 2 groupes.
    Si le petit groupe pèse moins de max_share de la classe, il est suspect.
    """

    acts = activations(model, x)
    suspects = []

    for label in torch.unique(y):
        class_idx = torch.where(y == label)[0]

        # Trop peu d'images pour former deux groupes qui aient un sens
        if len(class_idx) < 2 * n_components:
            continue

        class_acts = acts[class_idx].numpy()
        reduced = PCA(n_components=n_components, random_state=seed).fit_transform(class_acts)
        groups = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(reduced)
        groups = torch.from_numpy(groups)

        # Le plus petit des deux groupes est-il anormalement petit ?
        sizes = torch.bincount(groups, minlength=2)
        smallest = int(sizes.argmin())

        if sizes[smallest] / len(class_idx) < max_share:
            suspects.append(class_idx[groups == smallest])

    if not suspects:
        return torch.empty(0, dtype=torch.long)

    return torch.cat(suspects).sort().values


def remove_suspects(x, y, suspects):
    """Renvoie une copie du jeu de données sans les images suspectes."""

    keep = torch.ones(len(x), dtype=torch.bool)
    keep[suspects] = False

    return x[keep], y[keep]


def detection_scores(suspects, poisoned_idx):
    """Compare les suspects aux vrais indices empoisonnés.

    Précision : parmi les images accusées, part de vraies coupables.
    Rappel    : parmi les coupables, part de celles qui sont accusées.
    """

    suspects = set(torch.as_tensor(suspects).tolist())
    poisoned = set(torch.as_tensor(poisoned_idx).tolist())
    found = len(suspects & poisoned)

    precision = found / len(suspects) if suspects else 0.0
    recall = found / len(poisoned) if poisoned else 0.0

    return precision, recall


def apply_defense(name, x, y, seed=0):
    """Entraîne un modèle protégé par la défense choisie.

    Renvoie (model, suspects). suspects vaut None pour "none" et "trimmed_loss",
    qui ne désignent aucune image : la détection n'y est pas mesurable.
    """

    if name == "none":
        return train(x, y, seed=seed), None

    if name == "trimmed_loss":
        return train(x, y, seed=seed, trim=0.1), None

    if name == "loss_filter":
        # 1 seule époque : le modèle n'a pas encore mémorisé les fausses étiquettes
        first_model = train(x, y, epochs=1, seed=seed)
        suspects = loss_filter(first_model, x, y)
    elif name == "activation_clustering":
        first_model = train(x, y, seed=seed)
        suspects = activation_clustering(first_model, x, y)
    else:
        raise ValueError(f"Défense inconnue : {name}. Choix possibles : {DEFENSES}")

    # Réentraînement à zéro sur les images gardées
    x_clean, y_clean = remove_suspects(x, y, suspects)

    return train(x_clean, y_clean, seed=seed), suspects
