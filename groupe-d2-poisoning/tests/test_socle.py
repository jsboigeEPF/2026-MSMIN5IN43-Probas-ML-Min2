import torch

from src.d2.model import SmallCNN
from src.d2.train import (
    train,
    evaluate,
    per_sample_loss,
    activations
)


def test_entrainement_fonctionne():
    torch.manual_seed(0)
    x = torch.rand(500, 1, 28, 28)
    y = torch.randint(0, 10, (500,))

    model = train(
        x,
        y,
        epochs=1,
        seed=0
    )

    assert isinstance(model, SmallCNN)


def test_evaluate_retourne_une_precision_valide():
    x = torch.rand(100, 1, 28, 28)
    y = torch.randint(0, 10, (100,))
    model = SmallCNN()
    accuracy = evaluate(model, x, y)
    assert isinstance(accuracy, float)
    assert 0.0 <= accuracy <= 1.0


def test_per_sample_loss():
    x = torch.rand(20, 1, 28, 28)
    y = torch.randint(0, 10, (20,))
    model = SmallCNN()
    losses = per_sample_loss(model, x, y)
    assert losses.shape == (20,)
    assert torch.all(losses >= 0)


def test_activations():
    x = torch.rand(20, 1, 28, 28)
    model = SmallCNN()
    result = activations(model, x)
    assert result.shape == (20, 128)


def test_trimmed_loss_fonctionne():
    x = torch.rand(100, 1, 28, 28)
    y = torch.randint(0, 10, (100,))

    model = train(
        x,
        y,
        epochs=1,
        seed=0,
        trim=0.1
    )

    assert isinstance(model, SmallCNN)