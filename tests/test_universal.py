import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.block import Block
from src.gpt import GPT
from src.universal import UniversalGPT


@pytest.mark.parametrize("steps", [4, 8])
def test_recurrence_uses_one_block_and_adds_depth_before_each_call(steps):
    model = UniversalGPT(13, steps, 2, 16, 8).eval()
    ids = torch.arange(8).view(2, 4)
    inputs = []
    handle = model.block.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    with torch.no_grad():
        logits = model(ids)
        handle.remove()
        assert len(inputs) == steps
        assert [m for m in model.modules() if isinstance(m, Block)] == [model.block]
        h = model.tok(ids) + model.pos(torch.arange(ids.size(1)))
        for t in range(steps):
            expected_input = h + model.step(torch.tensor(t))
            torch.testing.assert_close(inputs[t], expected_input)
            h = model.block(expected_input)
        torch.testing.assert_close(logits, model.head(model.ln_f(h)))


@pytest.mark.parametrize(("steps", "step_encoding"), [(4, True), (8, True), (4, False)])
def test_future_suffix_cannot_change_prefix_logits(steps, step_encoding):
    model = UniversalGPT(13, steps, 2, 16, 8, step_encoding=step_encoding).eval()
    ids = torch.randint(0, 13, (2, 8))
    changed = ids.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 13
    with torch.no_grad():
        a, b = model(ids), model(changed)
    torch.testing.assert_close(a[:, :4], b[:, :4])
    assert not torch.allclose(a[:, 4:], b[:, 4:])


def test_without_depth_signal_equals_gpt_with_tied_blocks():
    model = UniversalGPT(13, 4, 2, 16, 8, step_encoding=False).eval()
    gpt = GPT(13, 4, 2, 16, 8).eval()
    gpt.tok, gpt.pos, gpt.ln_f, gpt.head = model.tok, model.pos, model.ln_f, model.head
    for i in range(len(gpt.blocks)):
        gpt.blocks[i] = model.block
    assert model.step is None
    with torch.no_grad():
        ids = torch.randint(0, 13, (2, 8))
        torch.testing.assert_close(model(ids), gpt(ids))


def test_depth_table_budget_is_constant_but_only_visited_rows_get_gradients():
    four = UniversalGPT(13, 4, 2, 16, 8)
    eight = UniversalGPT(13, 8, 2, 16, 8)
    assert four.step.weight.shape == eight.step.weight.shape == (8, 16)
    assert sum(p.numel() for p in four.parameters()) == sum(p.numel() for p in eight.parameters())
    for model in (four, eight):
        model(torch.arange(8).view(2, 4)).square().mean().backward()
        grad = model.step.weight.grad
        assert grad[:model.n_steps].abs().sum(dim=1).gt(0).all()
        assert grad[model.n_steps:].count_nonzero() == 0
        assert model.block.attn.qkv.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("steps", [0, 9])
def test_depth_must_fit_table(steps):
    with pytest.raises(ValueError, match="n_steps"):
        UniversalGPT(13, steps, 2, 16, 8)
