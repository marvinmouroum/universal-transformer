"""Property tests for src/act.py — does the code do what Graves' Eqs. 5-13 say?"""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.act import UniversalACT, halting_weights, ponder_cost  # noqa: E402
from src.universal import UniversalGPT  # noqa: E402


def graves(h, eps=0.01):
    """Eqs. 6-8 and 13 for ONE position, written as a loop: weights, N, R."""
    weights, cum = [], 0.0
    for n in range(1, len(h) + 1):
        if n == len(h) or cum + h[n - 1] >= 1 - eps:  # Eq. 7, or the cap M of Eq. 13
            return weights + [1 - cum] + [0.0] * (len(h) - n), n, 1 - cum
        weights.append(h[n - 1])
        cum += h[n - 1]


@pytest.mark.parametrize("steps", [1, 2, 5, 8])
def test_vectorized_halting_matches_the_equation_loop(steps):
    torch.manual_seed(steps)
    scores = torch.rand(3, steps, 7)
    weights, n, remainder = halting_weights(scores)
    for b in range(3):
        for t in range(7):
            expected, expected_n, expected_r = graves(scores[b, :, t].tolist())
            assert n[b, t] == expected_n
            assert remainder[b, t] == pytest.approx(expected_r, abs=1e-6)
            torch.testing.assert_close(weights[b, :, t], torch.tensor(expected), atol=1e-6, rtol=0)
    torch.testing.assert_close(weights.sum(1), torch.ones(3, 7))  # Eq. 6: a probability distribution
    assert weights.min() >= 0


def test_worked_examples_remainder_and_cap():
    # columns: halt on pass 2 | halt at once (h1 >= 1 - eps) | halt on pass 4 | never halts (cap 5)
    scores = torch.tensor([[[0.4, 0.995, 0.05, 0.1], [0.7, 0.3, 0.05, 0.1], [0.9, 0.9, 0.6, 0.1],
                            [0.5, 0.5, 0.6, 0.1], [0.5, 0.5, 0.6, 0.1]]], dtype=torch.float64)
    weights, n, remainder = halting_weights(scores)
    assert n.tolist() == [[2, 1, 4, 5]]
    assert remainder.tolist()[0] == pytest.approx([0.6, 1.0, 0.3, 0.6], abs=1e-12)  # Eq. 8
    # one row per pass 1..5, one column per position above
    expected = torch.tensor([[0.4, 1, 0.05, 0.1], [0.6, 0, 0.05, 0.1], [0, 0, 0.6, 0.1],
                             [0, 0, 0.3, 0.1], [0, 0, 0, 0.6]], dtype=torch.float64)
    torch.testing.assert_close(weights[0], expected, atol=1e-12, rtol=0)


def test_a_running_sum_exactly_at_the_threshold_halts():
    """Eq. 7 compares with >=: 0.5 + 0.25 reaches 1 - 0.25 exactly on pass 2."""
    weights, n, remainder = halting_weights(torch.tensor([0.5, 0.25, 0.25, 0.25]).view(1, 4, 1), eps=0.25)
    assert n.item() == 2 and remainder.item() == 0.5
    torch.testing.assert_close(weights[0, :, 0], torch.tensor([0.5, 0.5, 0.0, 0.0]))


def test_a_running_sum_one_ulp_below_the_threshold_does_not_halt():
    """0.98999995 is the float32 just below 0.99. Reconstructing the running sum as
    inclusive_sum - signal rounds it up to exactly 0.99; pass by pass it stays below."""
    scores = torch.tensor([0.98999995, 1.0, 0.3, 0.3, 0.3, 0.3]).view(1, 6, 1).requires_grad_(True)
    weights, n, remainder = halting_weights(scores)
    assert n.item() == 2 and remainder.item() == pytest.approx(1 - 0.98999995, abs=1e-7)
    torch.testing.assert_close(weights[0, :, 0], torch.tensor([0.98999995, 1 - 0.98999995, 0, 0, 0, 0]))
    ponder_cost(n, remainder).sum().backward()
    torch.testing.assert_close(scores.grad[0, :, 0], torch.tensor([-1.0, 0.0, 0, 0, 0, 0]))


def test_ponder_gradient_is_minus_one_on_every_pass_before_the_halting_one():
    """Eq. 14, with N held constant: d(N + R)/dh_n is -1 for n < N and 0 for n = N."""
    torch.manual_seed(0)
    scores = torch.rand(2, 6, 5, requires_grad=True)
    weights, n, remainder = halting_weights(scores)
    ponder_cost(n, remainder).sum().backward()
    for b in range(2):
        for t in range(5):
            k = int(n[b, t])
            torch.testing.assert_close(scores.grad[b, :k - 1, t], torch.full((k - 1,), -1.0), atol=1e-6, rtol=0)
            assert scores.grad[b, k - 1:, t].abs().max() < 1e-7


def test_steps_stay_between_one_and_the_cap():
    model = UniversalACT(13, 5, 2, 16, 8)
    for bias in (-3.0, 0.0, 3.0):
        torch.nn.init.constant_(model.halt.bias, bias)
        _, n, remainder = model(torch.randint(0, 13, (4, 8)))
        assert 1 <= n.min() and n.max() <= 5
        assert ((remainder > 0) & (remainder <= 1)).all()


def test_output_is_the_weighted_mean_of_the_pass_states():
    """Eq. 9: each pass's state enters the output with its halting probability."""
    torch.manual_seed(1)
    model = UniversalACT(13, 4, 2, 16, 8).eval()
    states = []
    handle = model.core.block.register_forward_hook(lambda m, i, o: states.append(o))
    with torch.no_grad():
        logits, n, remainder = model(torch.arange(8).view(2, 4))
        handle.remove()
        signals = torch.stack([torch.sigmoid(model.halt(s)).squeeze(-1) for s in states], 1)
        weights, expected_n, expected_remainder = halting_weights(signals, model.eps)
        expected = model.core.head(model.core.ln_f((torch.stack(states, 1) * weights[..., None]).sum(1)))
    torch.testing.assert_close(logits, expected)
    assert torch.equal(n, expected_n) and torch.equal(remainder, expected_remainder)


def test_future_tokens_cannot_change_a_position_s_logits_or_its_halting():
    model = UniversalACT(13, 5, 2, 16, 8).eval()
    ids = torch.randint(0, 13, (2, 8))
    changed = ids.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 13
    with torch.no_grad():
        a, n_a, _ = model(ids)
        b, n_b, _ = model(changed)
    torch.testing.assert_close(a[:, :4], b[:, :4])
    assert torch.equal(n_a[:, :4], n_b[:, :4])
    assert not torch.allclose(a[:, 4:], b[:, 4:])


def test_task_loss_reaches_both_the_block_and_the_halting_unit():
    model = UniversalACT(13, 4, 2, 16, 8)
    model(torch.randint(0, 13, (2, 6)))[0].square().mean().backward()
    assert model.halt.weight.grad.abs().sum() > 0
    assert model.core.block.attn.qkv.weight.grad.abs().sum() > 0


def constant_signal(eps, value=0.5):
    """An ACT model whose every position signals the same value after every pass
    (weight zero, so sigmoid(bias) does not depend on the state)."""
    model = UniversalACT(13, 4, 2, 16, 8, eps=eps).eval()
    torch.nn.init.zeros_(model.halt.weight)
    torch.nn.init.constant_(model.halt.bias, torch.logit(torch.tensor(value)).item())
    return model


def test_eps_decides_for_both_the_weights_and_the_early_stop():
    """A position signalling 0.5 halts on pass 2 unless 1 - eps is at most 0.5.
    With eps = 0 the second pass reaches the threshold exactly, so the early
    stop must fire there too: Eq. 7 compares with >=."""
    ids = torch.arange(8).view(2, 4)
    with torch.no_grad():
        assert (constant_signal(0.45)(ids)[1] == 2).all()  # 0.5 < 0.55
        assert (constant_signal(0.55)(ids)[1] == 1).all()  # 0.5 >= 0.45
        exact = constant_signal(0.0)
        calls = []
        handle = exact.core.block.register_forward_pre_hook(lambda m, a: calls.append(1))
        _, n, remainder = exact(ids, dynamic=True)
        handle.remove()
    assert (n == 2).all() and (remainder == 0.5).all() and len(calls) == 2


def test_dynamic_unroll_stops_at_the_slowest_position_and_matches_the_full_unroll():
    torch.manual_seed(3)
    model = UniversalACT(13, 6, 2, 16, 8, halting_bias=2.0).eval()
    ids = torch.randint(0, 13, (4, 8))
    calls = []
    handle = model.core.block.register_forward_pre_hook(lambda m, a: calls.append(1))
    with torch.no_grad():
        full, n, remainder = model(ids)
        calls.clear()
        dynamic, n_dynamic, remainder_dynamic = model(ids, dynamic=True)
        handle.remove()
    assert int(n.max()) < model.core.n_steps and len(calls) == int(n.max())
    torch.testing.assert_close(dynamic, full, atol=1e-5, rtol=1e-5)
    assert torch.equal(n, n_dynamic) and torch.equal(remainder, remainder_dynamic)


def test_a_position_that_halts_at_once_computes_the_one_pass_model():
    torch.manual_seed(5)
    act = UniversalACT(13, 6, 2, 16, 8, halting_bias=30.0).eval()
    fixed = UniversalGPT(13, 1, 2, 16, 8, step_encoding=False).eval()
    fixed.tok, fixed.pos, fixed.ln_f, fixed.head, fixed.block = (
        act.core.tok, act.core.pos, act.core.ln_f, act.core.head, act.core.block)
    ids = torch.randint(0, 13, (2, 8))
    with torch.no_grad():
        logits, n, remainder = act(ids)
        torch.testing.assert_close(logits, fixed(ids))  # weight 1 on pass 1, nothing else
    assert (n == 1).all() and (remainder == 1).all()


def test_the_time_penalty_alone_shortens_pondering():
    """Eq. 12: minimizing the ponder cost makes every position halt sooner."""
    torch.manual_seed(7)
    model = UniversalACT(13, 6, 2, 8, 6, halting_bias=-2.0)
    torch.nn.init.zeros_(model.halt.weight)  # every signal starts at sigmoid(-2)
    ids = torch.randint(0, 13, (8, 6))
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    before = ponder_cost(*model(ids)[1:]).mean().item()
    for _ in range(150):
        loss = ponder_cost(*model(ids)[1:]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = ponder_cost(*model(ids)[1:]).mean().item()
    assert before > 6 and after < 3  # N + R cannot drop below 1 + 1


def test_the_halting_unit_is_the_only_extra_cost():
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    shared = UniversalGPT(13, 6, 2, 16, 8, step_encoding=False, max_steps=6)
    assert count(UniversalACT(13, 6, 2, 16, 8)) - count(shared) == 16 + 1  # W_h and b_h
