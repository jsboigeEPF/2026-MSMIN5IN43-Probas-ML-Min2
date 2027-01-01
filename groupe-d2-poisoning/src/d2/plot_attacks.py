"""Figures des attaques pour le notebook et les slides (role B).

  python -m src.d2.plot_attacks
    -> results/figures/attaques_asr_ca.png   (ASR et CA selon le taux)
    -> results/figures/exemples_attaques.png (une image par attaque)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.d2.attacks import badnets, clean_label, label_flip

RACINE = Path(__file__).resolve().parents[2]
RESULTATS = RACINE / "results" / "attacks.jsonl"
FIGURES = RACINE / "results" / "figures"
NOMS = {"label_flip": "Label flipping (7 -> 1)", "badnets": "BadNets", "clean_label": "Clean-label"}


def courbes(fichier=RESULTATS, sortie=FIGURES / "attaques_asr_ca.png"):
    lignes = [json.loads(l) for l in open(fichier, encoding="utf-8") if l.strip()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for attaque, nom in NOMS.items():
        pts = sorted((l["rate"] * 100, l["asr"] * 100, l["ca"] * 100) for l in lignes if l["attack"] == attaque)
        if not pts:
            continue
        t, asr, ca = zip(*pts)
        ax1.plot(t, asr, marker="o", label=nom)
        ax2.plot(t, ca, marker="o", label=nom)
    ax1.set(title="Reussite de l'attaque (ASR)", xlabel="Taux d'empoisonnement (%)", ylabel="ASR (%)", ylim=(0, 105))
    ax2.set(title="Precision sur le test propre (CA)", xlabel="Taux d'empoisonnement (%)", ylabel="CA (%)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=150)
    print(f"Figure ecrite : {sortie}")


def exemples(x, y, sortie=FIGURES / "exemples_attaques.png"):
    """Une image empoisonnee par attaque, avec son etiquette avant -> apres."""
    cas = []
    for nom, attaque in (("Label flipping", label_flip), ("BadNets", badnets), ("Clean-label", clean_label)):
        x2, y2, idx = attaque(x, y, rate=0.001, seed=0)
        i = idx[0]
        cas.append((nom, x[i], x2[i], int(y[i]), int(y2[i])))
    fig, axes = plt.subplots(2, 3, figsize=(8, 5.5))
    for j, (nom, avant, apres, ea, ep) in enumerate(cas):
        axes[0, j].imshow(avant[0], cmap="gray")
        axes[0, j].set_title(f"{nom}\noriginal, etiquette {ea}", fontsize=10)
        axes[1, j].imshow(apres[0], cmap="gray")
        axes[1, j].set_title(f"empoisonne, etiquette {ep}", fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=150)
    print(f"Figure ecrite : {sortie}")


if __name__ == "__main__":
    from src.d2.data import load_mnist
    x, y, _, _ = load_mnist(root=str(RACINE / "data"))
    exemples(x, y)
    if RESULTATS.exists():
        courbes()
    else:
        print("results/attacks.jsonl absent : lancer d'abord python -m src.d2.run_attacks")
