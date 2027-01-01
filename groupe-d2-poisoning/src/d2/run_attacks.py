"""Mesure des 3 attaques sur MNIST (role B).

Pour chaque attaque et chaque taux d'empoisonnement :
  1. on empoisonne le jeu d'entrainement (attacks.py, role B) ;
  2. on entraine le modele du socle (train.py, role A) ;
  3. on mesure la CA (precision sur le test propre) et l'ASR (reussite de l'attaque).

Commandes (depuis groupe-d2-poisoning, .venv active) :
  python -m src.d2.run_attacks --check     # point de controle : BadNets a 1 %
  python -m src.d2.run_attacks             # grille complete -> results/attacks.jsonl
  python -m src.d2.run_attacks --subset 20000 --epochs 1   # version rapide
"""
import argparse
import json
import time
from pathlib import Path

from src.d2.attacks import ATTAQUES, asr_set
from src.d2.data import load_mnist
from src.d2.train import evaluate, train

RACINE = Path(__file__).resolve().parents[2]          # groupe-d2-poisoning/
SORTIE = RACINE / "results" / "attacks.jsonl"
TAUX = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]


def charger(subset=None):
    """MNIST (fonction de A), eventuellement reduit aux `subset` premieres images."""
    x, y, xt, yt = load_mnist(root=str(RACINE / "data"))
    if subset:
        x, y = x[:subset], y[:subset]
    return x, y, xt, yt


def mesurer(model, attaque, xt, yt):
    """CA et ASR d'un modele deja entraine."""
    xa, ya = asr_set(xt, yt, attaque)
    return evaluate(model, xt, yt), evaluate(model, xa, ya)


def evaluer_attaque(attaque, rate, donnees, seed=0, epochs=2):
    """Empoisonne, entraine, mesure. Renvoie un dictionnaire (une ligne du jsonl)."""
    x, y, xt, yt = donnees
    debut = time.time()
    x2, y2, idx = ATTAQUES[attaque](x, y, rate, seed=seed)
    model = train(x2, y2, epochs=epochs, seed=seed)
    ca, asr = mesurer(model, attaque, xt, yt)
    return {
        "attack": attaque, "rate": rate, "seed": seed, "epochs": epochs,
        "n_train": len(y), "n_poison": len(idx),
        "ca": round(ca, 4), "asr": round(asr, 4),
        "temps_s": round(time.time() - debut, 1),
    }


def grille(donnees, taux=TAUX, seed=0, epochs=2, sortie=SORTIE):
    """Toutes les attaques x tous les taux. Le modele propre (taux 0) est
    entraine une seule fois et sert de reference aux 3 attaques."""
    x, y, xt, yt = donnees
    sortie.parent.mkdir(parents=True, exist_ok=True)
    lignes = []

    debut = time.time()
    propre = train(x, y, epochs=epochs, seed=seed)
    temps_propre = round(time.time() - debut, 1)

    with open(sortie, "w", encoding="utf-8") as f:
        for attaque in ATTAQUES:
            for rate in taux:
                if rate == 0:
                    ca, asr = mesurer(propre, attaque, xt, yt)
                    ligne = {"attack": attaque, "rate": 0.0, "seed": seed, "epochs": epochs,
                             "n_train": len(y), "n_poison": 0,
                             "ca": round(ca, 4), "asr": round(asr, 4), "temps_s": temps_propre}
                else:
                    try:
                        ligne = evaluer_attaque(attaque, rate, donnees, seed=seed, epochs=epochs)
                    except ValueError as e:          # ex. pas assez de 7 pour label_flip
                        print(f"[saute] {attaque} a {rate:.1%} : {e}")
                        continue
                print(f"{attaque:12} taux {rate:6.1%}  CA {ligne['ca']:.3f}  ASR {ligne['asr']:.3f}")
                f.write(json.dumps(ligne) + "\n")
                f.flush()
                lignes.append(ligne)
    print(f"\n{len(lignes)} lignes ecrites dans {sortie}")
    return lignes


def main():
    p = argparse.ArgumentParser(description="Mesure des attaques par empoisonnement")
    p.add_argument("--check", action="store_true", help="seulement BadNets a 1 %% (point de controle)")
    p.add_argument("--subset", type=int, default=None, help="nombre d'images d'entrainement (defaut : toutes)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    donnees = charger(a.subset)
    if a.check:
        r = evaluer_attaque("badnets", 0.01, donnees, seed=a.seed, epochs=a.epochs)
        print(json.dumps(r, indent=2))
        print("Attendu : CA proche du modele propre (~98 %) et ASR proche de 100 %.")
    else:
        grille(donnees, seed=a.seed, epochs=a.epochs)


if __name__ == "__main__":
    main()
