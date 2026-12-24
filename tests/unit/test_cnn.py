import torch

from models.vision.cnn import SimpleCNN
from runtime.torch_engine import TorchEngine


def test_output_shape_for_any_batch_size():
    model = SimpleCNN().eval()
    with torch.inference_mode():
        for b in (1, 7, 32):
            assert model(torch.randn(b, 3, 32, 32)).shape == (b, 10)


def test_eval_mode_is_deterministic(random_model):
    engine = TorchEngine(random_model)
    x = torch.randn(4, 3, 32, 32)
    assert torch.equal(engine.predict(x).probabilities, engine.predict(x).probabilities)


def test_batched_predictions_match_single_predictions(random_model):
    """Batching must not change answers: running N images together has to give
    the same outputs as running each one alone. This only holds in eval mode;
    in train mode BatchNorm would mix statistics across the batch."""
    engine = TorchEngine(random_model)
    torch.manual_seed(1)
    x = torch.randn(16, 3, 32, 32)
    batched = engine.predict(x).probabilities
    single = torch.cat([engine.predict(x[i : i + 1]).probabilities for i in range(16)])
    torch.testing.assert_close(batched, single, rtol=1e-4, atol=1e-5)
    assert torch.equal(batched.argmax(1), single.argmax(1))


def test_train_mode_would_break_equivalence():
    """Shows *why* model.eval() matters: in train mode, BatchNorm uses
    batch statistics, so an image's output depends on its batch-mates."""
    torch.manual_seed(0)
    model = SimpleCNN().train()
    x = torch.randn(8, 3, 32, 32)
    with torch.no_grad():
        alone = model(x[:1])
        together = model(x)[:1]
    assert not torch.allclose(alone, together)
