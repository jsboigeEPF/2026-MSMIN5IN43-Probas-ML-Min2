import argparse
import time
from pathlib import Path

from src.d2.data import load_mnist
from src.d2.run_attacks import charger, grille, TAUX
from src.d2.check_defenses import grille_defenses, ATTACKS, RATES, SEEDS

RACINE = Path(__file__).resolve().parents[2]
RESULTATS = RACINE / "results"

def executer(subset=None, epochs=2, seed=0):
    debut = time.time()
    print("\n" + "=" * 60)
    print("1. EXPERIENCES D'ATTAQUES")
    print("=" * 60)
    donnees = charger(subset)

    resultats_attaques = grille(
        donnees,
        taux=TAUX,
        seed=seed,
        epochs=epochs,
        sortie=RESULTATS / "attacks.jsonl",
    )

    print("\n" + "=" * 60)
    print("2. EXPERIENCES DE DEFENSES")
    print("=" * 60)

    resultats_defenses = grille_defenses(
        donnees=donnees,
        names=ATTACKS,
        rates=RATES,
        seeds=SEEDS,
        output=RESULTATS / "check_defenses.jsonl",
    )

    duree = round(time.time() - debut, 1)
    print("\n" + "=" * 60)
    print("BILAN")
    print("=" * 60)
    print(f"Expériences d'attaques : {len(resultats_attaques)}")
    print(f"Expériences de défenses : {len(resultats_defenses)}")
    print(f"Durée totale : {duree} secondes")
    return resultats_attaques, resultats_defenses

def main():
    parser = argparse.ArgumentParser(
        description="Lancement complet des expériences D2"
    )
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    executer(
        subset=args.subset,
        epochs=args.epochs,
        seed=args.seed,
    )

if __name__ == "__main__":
    main()
