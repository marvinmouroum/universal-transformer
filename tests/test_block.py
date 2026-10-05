"""Property tests for src/block.py — does the code do what §3.1/§3.3 say?"""

import sys
import pathlib

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.block import Block  # noqa: E402

torch.manual_seed(17)


def test_output_shape_and_residual_dominance_at_init():
    """Pre-LN + residual: at init the block is a small PERTURBATION of x,
    not a rewrite — LN(sublayer) outputs are ~zero-mean small vectors."""
    block = Block(n_embd=32, n_head=4)
    block.eval()
    x = torch.randn(2, 8, 32)
    out = block(x)
    assert out.shape == x.shape
    assert torch.corrcoef(torch.stack([x.flatten(), out.flatten()]))[0, 1] > 0.9


def test_mlp_is_position_wise():
    """§3.3: the MLP acts on each position independently — permuting the
    sequence axis before the MLP permutes its output identically."""
    torch.manual_seed(3)
    block = Block(n_embd=16, n_head=2)
    block.eval()
    x = torch.randn(1, 5, 16)
    attn_only = x + block.attn(block.ln1(x))
    perm = torch.tensor([4, 1, 3, 0, 2])
    direct = block.mlp(block.ln2(attn_only))
    on_permuted = block.mlp(block.ln2(attn_only[:, perm]))
    assert torch.allclose(on_permuted, direct[:, perm], atol=1e-6)


def test_causality_through_both_sublayers():
    """Perturbing positions > t must leave outputs <= t bit-identical —
    the MLP cannot smuggle future info because it never mixes positions."""
    block = Block(n_embd=12, n_head=3)
    block.eval()
    x = torch.randn(1, 6, 12)
    with torch.no_grad():
        base = block(x)
        perturbed = x.clone()
        perturbed[0, 4:] += 100.0
        changed = block(perturbed)
    assert torch.allclose(base[0, :4], changed[0, :4], atol=1e-5)


def test_layernorm_normalizes_across_features_not_positions():
    """LN(0) over a row of equal values gives zeros (nothing to normalize),
    while a row with variance is scaled to unit variance per position."""
    ln = torch.nn.LayerNorm(4)
    equal = torch.full((3, 4), 2.0)
    assert torch.allclose(ln(equal), torch.zeros(3, 4), atol=1e-6)
    varied = ln(torch.tensor([[1.0, 3.0, -1.0, -3.0]]))
    assert torch.isclose(varied.var(unbiased=False), torch.tensor(1.0), atol=1e-5)


def test_dropout_is_train_only_and_reactivates_in_eval():
    torch.manual_seed(5)
    block = Block(n_embd=8, n_head=2, dropout=0.5)
    x = torch.randn(1, 4, 8)
    block.train()
    assert not torch.allclose(block(x), block(x))  # stochastic in training
    block.eval()
    assert torch.allclose(block(x), block(x))  # deterministic in eval


def test_gradients_flow_through_both_residual_streams():
    block = Block(n_embd=8, n_head=2)
    block(torch.randn(2, 5, 8)).sum().backward()
    assert block.ln1.weight.grad is not None and block.attn.qkv.weight.grad is not None
    assert block.ln2.weight.grad is not None
    assert block.mlp[0].weight.grad.abs().sum() > 0
    assert block.mlp[3].weight.grad.abs().sum() > 0


def test_mlp_widens_4x():
    block = Block(n_embd=16, n_head=2)
    assert block.mlp[0].out_features == 64  # §3.3: inner layer = 4 * d_model
    assert block.mlp[3].out_features == 16
