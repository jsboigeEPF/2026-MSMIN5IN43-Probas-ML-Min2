"""Tests du script de mesure des attaques (role B), sur de fausses donnees."""
import json

import torch

from src.d2.run_attacks import evaluer_attaque, grille


def fausses_donnees(n=300, nt=100):
    g = torch.Generator().manual_seed(0)
    x = torch.rand(n, 1, 28, 28, generator=g) * 0.5
    y = torch.arange(n) % 10
    xt = torch.rand(nt, 1, 28, 28, generator=g) * 0.5
    yt = torch.arange(nt) % 10
    return x, y, xt, yt


def test_evaluer_attaque_renvoie_une_ligne_valide():
    r = evaluer_attaque("badnets", 0.05, fausses_donnees(), epochs=1)
    assert r["attack"] == "badnets" and r["n_poison"] == 15
    assert 0 <= r["ca"] <= 1 and 0 <= r["asr"] <= 1


def test_grille_ecrit_le_jsonl(tmp_path):
    sortie = tmp_path / "attacks.jsonl"
    lignes = grille(fausses_donnees(), taux=[0.0, 0.05], epochs=1, sortie=sortie)
    lues = [json.loads(l) for l in sortie.read_text().splitlines()]
    assert lues == lignes
    assert {l["attack"] for l in lues} == {"label_flip", "badnets", "clean_label"}
    assert len(lues) == 6                         # 3 attaques x 2 taux
