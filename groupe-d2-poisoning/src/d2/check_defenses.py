"""Mesure chaque défense contre chaque attaque.

    python -m src.d2.check_defenses                  # tout (3 graines, environ 30 min)
    python -m src.d2.check_defenses badnets 0.01     # une attaque, un taux
"""

import json
import sys
import time
from pathlib import Path

from src.d2.data import load_mnist
from src.d2.defenses import DEFENSES, apply_defense, detection_scores
from src.d2.train import evaluate

try:
    from src.d2 import attacks
    OUTPUT = Path("results/check_defenses.jsonl")
except ImportError:
    from src.d2 import attacks_provisoire as attacks
    OUTPUT = Path("results/check_defenses_provisoire.jsonl")

ATTACKS = ("label_flip", "badnets", "clean_label")
RATES = (0.01, 0.05)
SEEDS = (0, 1, 2)

def attack_success_rate(model, attack, x_test, y_test):
    if attack == "label_flip":
        x = x_test[y_test == 7]
        target = 1
    else:
        x = attacks.add_trigger(x_test[y_test != 0])
        target = 0

    labels_cibles = y_test.new_full((len(x),), target)
    return evaluate(model, x, labels_cibles)

def grille_defenses(
    donnees=None,
    names=ATTACKS,
    rates=RATES,
    seeds=SEEDS,
    output=OUTPUT,
):
    if donnees is None:
        donnees = load_mnist()
    x_train, y_train, x_test, y_test = donnees
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lignes = []
    with output.open("w", encoding="utf-8") as file:
        for seed in seeds:
            for attack in names:
                for rate in rates:
                    x, y, idx = getattr(attacks, attack)(
                        x_train, y_train, rate, seed=seed
                    )

                    for defense in DEFENSES:
                        start = time.time()
                        model, suspects = apply_defense(
                            defense, x, y, seed=seed
                        )
                        row = {
                            "attack": attack,
                            "rate": rate,
                            "defense": defense,
                            "seed": seed,
                            "ca": round(evaluate(model, x_test, y_test), 4),
                            "asr": round(
                                attack_success_rate(
                                    model, attack, x_test, y_test
                                ), 4
                            ),
                            "det_precision": None,
                            "det_recall": None,
                            "n_removed": 0,
                            "temps_s": round(time.time() - start, 1),
                        }
                        if suspects is not None:
                            precision, recall = detection_scores(
                                suspects, idx
                            )
                            row["det_precision"] = round(precision, 4)
                            row["det_recall"] = round(recall, 4)
                            row["n_removed"] = len(suspects)
                        print(row, flush=True)
                        file.write(json.dumps(row) + "\n")
                        file.flush()
                        lignes.append(row)
    print(f"\n{len(lignes)} lignes écrites dans {output}")
    return lignes


def main():
    names = (sys.argv[1],) if len(sys.argv) > 1 else ATTACKS
    rates = (float(sys.argv[2]),) if len(sys.argv) > 2 else RATES
    print(f"Attaques utilisées : {attacks.__name__}")
    grille_defenses(names=names, rates=rates)

if __name__ == "__main__":
    main()