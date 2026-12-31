import pytest
import torch

from orion.model import ModelConfig, OrionTransformer
from orion.model.layers import RMSNorm, RotaryEmbedding


@pytest.fixture
def small_config():
    return ModelConfig(
        vocab_size=128,
        max_seq_len=32,
        n_layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
    )


def test_production_parameter_count():
    config = ModelConfig.from_yaml("configs/model.yaml")
    model = OrionTransformer(config)

    assert model.count_parameters() == 30_153_216


def test_output_shape(small_config):
    model = OrionTransformer(small_config)
    tokens = torch.randint(0, 128, (2, 12))

    logits = model(tokens)

    assert logits.shape == (2, 12, 128)


def test_causal_masking(small_config):
    torch.manual_seed(42)

    model = OrionTransformer(small_config)
    model.eval()

    original = torch.tensor([[1, 2, 3, 4, 5]])
    modified = torch.tensor([[1, 2, 3, 99, 100]])

    with torch.no_grad():
        original_logits = model(original)
        modified_logits = model(modified)

    # Changing future tokens must not change earlier predictions.
    torch.testing.assert_close(
        original_logits[:, :3],
        modified_logits[:, :3],
        rtol=1e-5,
        atol=1e-6,
    )


def test_backward_pass(small_config):
    model = OrionTransformer(small_config)
    tokens = torch.randint(0, 128, (2, 8))

    logits = model(tokens)
    loss = logits.square().mean()
    loss.backward()

    assert model.token_embedding.weight.grad is not None
    assert model.blocks[0].attention.q_proj.weight.grad is not None
    assert model.blocks[0].mlp.gate_proj.weight.grad is not None


def test_embedding_is_tied(small_config):
    model = OrionTransformer(small_config)

    # The output projection directly uses token_embedding.weight.
    assert model.count_parameters() == sum(p.numel() for p in model.parameters())
    assert not hasattr(model, "lm_head")


def test_rejects_long_sequence(small_config):
    model = OrionTransformer(small_config)
    tokens = torch.randint(0, 128, (1, 33))

    with pytest.raises(ValueError, match="Sequence length"):
        model(tokens)


def test_rejects_invalid_token(small_config):
    model = OrionTransformer(small_config)
    tokens = torch.tensor([[0, 1, 128]])

    with pytest.raises(ValueError, match="Token ID"):
        model(tokens)


def test_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        ModelConfig(d_model=64, n_heads=4, head_dim=32)


def test_rmsnorm_shape():
    norm = RMSNorm(64)
    x = torch.randn(2, 5, 64)

    assert norm(x).shape == x.shape


def test_rope_shape():
    rope = RotaryEmbedding(16)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 2, 8, 16)

    rotated_q, rotated_k = rope(q, k)

    assert rotated_q.shape == q.shape
    assert rotated_k.shape == k.shape
