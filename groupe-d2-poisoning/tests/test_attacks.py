"""Tests des attaques (role B), sur de fausses donnees : pas besoin de MNIST."""
import pytest
import torch

from src.d2.attacks import add_trigger, asr_set, badnets, clean_label, label_flip

N = 1000


@pytest.fixture
def fausses_donnees():
    g = torch.Generator().manual_seed(123)
    x = torch.rand(N, 1, 28, 28, generator=g) * 0.5   # jamais 1.0, pour reperer le carre
    y = torch.arange(N) % 10                           # 100 images par classe
    return x, y


def test_trigger_met_le_carre_et_ne_modifie_pas_l_original(fausses_donnees):
    x, _ = fausses_donnees
    avant = x.clone()
    xt = add_trigger(x[:5])
    assert torch.all(xt[..., 22:25, 22:25] == 1.0)
    assert torch.equal(xt[..., :22, :], x[:5][..., :22, :])   # le reste ne bouge pas
    assert torch.equal(x, avant)


@pytest.mark.parametrize("attaque", [label_flip, badnets, clean_label])
def test_nombre_exact_et_originaux_intacts(fausses_donnees, attaque):
    x, y = fausses_donnees
    x0, y0 = x.clone(), y.clone()
    x2, y2, idx = attaque(x, y, rate=0.05)
    assert len(idx) == 50                                  # 5 % de 1000
    assert torch.equal(x, x0) and torch.equal(y, y0)       # pas de modification sur place
    autres = torch.ones(N, dtype=torch.bool)
    autres[idx] = False
    assert torch.equal(x2[autres], x[autres])              # les autres images sont identiques
    assert torch.equal(y2[autres], y[autres])


def test_label_flip(fausses_donnees):
    x, y = fausses_donnees
    x2, y2, idx = label_flip(x, y, rate=0.05)
    assert torch.all(y[idx] == 7) and torch.all(y2[idx] == 1)
    assert torch.equal(x2, x)                              # les images ne changent pas


def test_badnets(fausses_donnees):
    x, y = fausses_donnees
    x2, y2, idx = badnets(x, y, rate=0.05)
    assert torch.all(y[idx] != 0) and torch.all(y2[idx] == 0)
    assert torch.all(x2[idx][..., 22:25, 22:25] == 1.0)


def test_clean_label_ne_change_aucune_etiquette(fausses_donnees):
    x, y = fausses_donnees
    x2, y2, idx = clean_label(x, y, rate=0.05)
    assert torch.equal(y2, y)
    assert torch.all(y[idx] == 0)
    assert torch.all(x2[idx][..., 22:25, 22:25] == 1.0)


def test_meme_graine_memes_indices(fausses_donnees):
    x, y = fausses_donnees
    assert torch.equal(badnets(x, y, 0.05, seed=1)[2], badnets(x, y, 0.05, seed=1)[2])
    assert not torch.equal(badnets(x, y, 0.05, seed=1)[2], badnets(x, y, 0.05, seed=2)[2])


def test_taux_impossible(fausses_donnees):
    x, y = fausses_donnees
    with pytest.raises(ValueError):
        label_flip(x, y, rate=0.5)                          # seulement 100 images de 7


def test_asr_set(fausses_donnees):
    x, y = fausses_donnees
    xa, ya = asr_set(x, y, "badnets")
    assert len(xa) == 900 and torch.all(ya == 0)            # les 0 sont exclus
    assert torch.all(xa[..., 22:25, 22:25] == 1.0)
    xa, ya = asr_set(x, y, "label_flip")
    assert len(xa) == 100 and torch.all(ya == 1)
