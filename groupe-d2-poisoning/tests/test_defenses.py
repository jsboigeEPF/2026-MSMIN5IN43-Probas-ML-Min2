import pytest
import torch
import torch.nn as nn

from src.d2.defenses import (
    activation_clustering,
    apply_defense,
    detection_scores,
    loss_filter,
    remove_suspects,
)
from src.d2.model import SmallCNN
from src.d2.train import per_sample_loss, train


def fake_data(n=500):
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(n, 1, 28, 28, generator=generator)
    y = torch.randint(0, 10, (n,), generator=generator)
    return x, y


class FakeModel(nn.Module):
    """Les "activations" sont simplement les 128 premiers pixels."""

    def get_activations(self, x):
        return torch.flatten(x, start_dim=1)[:, :128]


def test_loss_filter_renvoie_frac_n_indices():
    x, y = fake_data()
    suspects = loss_filter(SmallCNN(), x, y, frac=0.05)
    assert len(suspects) == 25
    assert len(torch.unique(suspects)) == 25


def test_loss_filter_prend_les_plus_fortes_pertes():
    x, y = fake_data()
    model = SmallCNN()
    suspects = loss_filter(model, x, y, frac=0.05)
    losses = per_sample_loss(model, x, y)
    keep = torch.ones(len(x), dtype=torch.bool)
    keep[suspects] = False
    assert losses[suspects].min() >= losses[keep].max()


def test_trimmed_loss_tourne():
    x, y = fake_data()
    assert isinstance(train(x, y, epochs=1, trim=0.1), SmallCNN)


def test_activation_clustering_retrouve_un_petit_groupe():
    # 200 points normaux et 20 points éloignés, tous dans la même classe
    x, _ = fake_data(220)
    x = x * 0.1
    x[200:] += 5
    y = torch.zeros(220, dtype=torch.long)
    suspects = activation_clustering(FakeModel(), x, y)
    assert suspects.tolist() == list(range(200, 220))


def test_activation_clustering_ignore_deux_groupes_equilibres():
    # 50 % / 50 % : au-dessus du seuil de 35 %, rien n'est suspect
    x, _ = fake_data(200)
    x = x * 0.1
    x[100:] += 5
    y = torch.zeros(200, dtype=torch.long)
    assert len(activation_clustering(FakeModel(), x, y)) == 0


def test_remove_suspects_ne_modifie_pas_l_original():
    x, y = fake_data(10)
    x_before = x.clone()
    x2, y2 = remove_suspects(x, y, torch.tensor([0, 3]))
    assert len(x2) == len(y2) == 8
    assert torch.equal(x2[0], x[1])
    assert torch.equal(x, x_before)


def test_detection_scores():
    # 4 accusées dont 2 coupables ; 5 coupables en tout
    precision, recall = detection_scores(
        torch.tensor([1, 2, 3, 4]), torch.tensor([3, 4, 5, 6, 7])
    )
    assert precision == 0.5
    assert recall == 0.4
    assert detection_scores(torch.tensor([]), torch.tensor([1])) == (0.0, 0.0)


def test_apply_defense_refuse_un_nom_inconnu():
    x, y = fake_data(10)
    with pytest.raises(ValueError):
        apply_defense("inconnue", x, y)
