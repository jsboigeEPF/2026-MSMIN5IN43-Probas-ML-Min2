"""Attaques par empoisonnement de donnees (role B).

Toutes les attaques suivent le contrat du README :
    attaque(x, y, rate, seed=0, ...) -> x2, y2, idx

- x : images, tenseur float entre 0 et 1, forme N x 1 x 28 x 28
- y : etiquettes, tenseur d'entiers de taille N
- rate : part de TOUT le jeu d'entrainement a empoisonner (0.01 = 1 %)
- x2, y2 : copies modifiees (les originaux ne sont jamais touches)
- idx : indices (tries) des exemples empoisonnes, pour mesurer les defenses de C
"""
import torch

TRIGGER_SIZE = 3          # carre blanc de 3 x 3 pixels
TRIGGER_START = 22        # lignes et colonnes 22, 23, 24 (coin bas droit, dans la zone vue par le CNN)


def add_trigger(x: torch.Tensor) -> torch.Tensor:
    """Renvoie une COPIE de x avec le carre blanc dans le coin bas droit."""
    x2 = x.clone()
    fin = TRIGGER_START + TRIGGER_SIZE
    x2[..., TRIGGER_START:fin, TRIGGER_START:fin] = 1.0
    return x2


def _nb_a_empoisonner(n_total: int, rate: float) -> int:
    if not 0 <= rate <= 1:
        raise ValueError(f"rate doit etre entre 0 et 1, recu {rate}")
    return int(round(rate * n_total))


def _tirer(candidats: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    """Tire n indices parmi les candidats, de facon reproductible."""
    if n > len(candidats):
        raise ValueError(f"impossible d'empoisonner {n} exemples : seulement {len(candidats)} candidats")
    g = torch.Generator().manual_seed(seed)
    choix = candidats[torch.randperm(len(candidats), generator=g)[:n]]
    return torch.sort(choix).values


def label_flip(x, y, rate, seed=0, source=7, target=1):
    """Attaque 1 : des images de `source` (7) recoivent l'etiquette `target` (1).

    Les images ne changent pas, seules les etiquettes sont fausses.
    """
    n = _nb_a_empoisonner(len(y), rate)
    idx = _tirer(torch.nonzero(y == source).flatten(), n, seed)
    x2, y2 = x.clone(), y.clone()
    y2[idx] = target
    return x2, y2, idx


def badnets(x, y, rate, seed=0, target=0):
    """Attaque 2 (BadNets, Gu et al. 2017) : des images d'autres chiffres que
    `target` recoivent le carre blanc ET l'etiquette `target`."""
    n = _nb_a_empoisonner(len(y), rate)
    idx = _tirer(torch.nonzero(y != target).flatten(), n, seed)
    x2, y2 = x.clone(), y.clone()
    x2[idx] = add_trigger(x[idx])
    y2[idx] = target
    return x2, y2, idx


def clean_label(x, y, rate, seed=0, target=0):
    """Attaque 3 (clean-label) : des images de `target` recoivent le carre blanc,
    mais AUCUNE etiquette n'est modifiee (plus difficile a reperer)."""
    n = _nb_a_empoisonner(len(y), rate)
    idx = _tirer(torch.nonzero(y == target).flatten(), n, seed)
    x2, y2 = x.clone(), y.clone()
    x2[idx] = add_trigger(x[idx])
    return x2, y2, idx


def asr_set(x_test, y_test, attack, source=7, target=None):
    """Jeu de test pour mesurer la reussite d'une attaque (ASR).

    Renvoie (xa, ya) tels que : ASR = evaluate(model, xa, ya)  (fonction de A).
    - label_flip : les 7 du test, avec l'etiquette visee 1
    - badnets / clean_label : les images qui ne sont PAS deja de la classe
      visee, avec le carre blanc, et l'etiquette visee 0
    """
    if attack == "label_flip":
        target = 1 if target is None else target
        garde = y_test == source
        xa = x_test[garde].clone()
    elif attack in ("badnets", "clean_label"):
        target = 0 if target is None else target
        garde = y_test != target
        xa = add_trigger(x_test[garde])
    else:
        raise ValueError(f"attaque inconnue : {attack}")
    ya = torch.full((len(xa),), target, dtype=y_test.dtype)
    return xa, ya


ATTAQUES = {"label_flip": label_flip, "badnets": badnets, "clean_label": clean_label}
