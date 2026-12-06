"""Parity: step12_act.py's inline halting and ACT model and the canonical
src/act.py must compute the same thing; the objective, the reporting and the
experiment loop must do what their names and the report claim."""

import pathlib
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import step12_act as step12  # noqa: E402  (safe: training runs under main())
from src.act import UniversalACT as Library  # noqa: E402
from src.act import halting_weights as library_halting  # noqa: E402
from src.gpt import GPT  # noqa: E402


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(step12, "DEVICE", "cpu")


def batch(task, seed=0):
    return task.sample(4, step12.SYMBOLS, torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("steps", [1, 3, 8])
def test_inline_and_library_halting_agree_in_values_and_gradients(steps):
    torch.manual_seed(steps)
    inline_scores = torch.rand(2, steps, 5, requires_grad=True)
    library_scores = inline_scores.detach().clone().requires_grad_(True)
    a = step12.halting_weights(inline_scores)
    b = library_halting(library_scores, step12.EPS)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y)
    (a[1] + a[2]).sum().backward()  # ponder cost: steps carry no gradient, the remainder does
    (b[1] + b[2]).sum().backward()
    torch.testing.assert_close(inline_scores.grad, library_scores.grad)


def test_inline_and_library_share_the_boundary_cases():
    ulp = torch.tensor([0.98999995, 1.0, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]).view(1, 8, 1)
    for result in (step12.halting_weights(ulp), library_halting(ulp)):
        assert result[1].item() == 2 and result[2].item() == pytest.approx(0.01000005, abs=1e-7)
    exact = torch.tensor([0.5, 0.25, 0.25, 0.25]).view(1, 4, 1)  # 0.75 reaches 1 - 0.25 exactly
    for result in (step12.halting_weights(exact, 0.25), library_halting(exact, 0.25)):
        assert result[1].item() == 2 and result[2].item() == 0.5


def test_inline_threshold_is_inclusive_for_the_weights_and_the_early_stop(cpu, monkeypatch):
    """Every signal exactly 0.5 reaches 1 - 0.5 after one pass: Eq. 7 halts there."""
    monkeypatch.setattr(step12, "EPS", 0.5)
    model = step12.UniversalACT(step12.VOCAB, 4)
    torch.nn.init.zeros_(model.halt.weight)
    torch.nn.init.zeros_(model.halt.bias)  # sigmoid(0) = 0.5, whatever the state
    calls = []
    handle = model.core.block.register_forward_pre_hook(lambda m, a: calls.append(1))
    with torch.no_grad():
        _, n, remainder = model(torch.arange(8).view(2, 4), dynamic=True)
        handle.remove()
    assert (n == 1).all() and (remainder == 1).all() and len(calls) == 1  # halt at once: R = 1


@pytest.mark.parametrize("dynamic", [False, True])
def test_inline_and_library_act_models_match_in_logits_steps_passes_and_gradients(dynamic, cpu):
    torch.manual_seed(4)
    inline = step12.UniversalACT(step12.VOCAB, 8)
    library = Library(step12.VOCAB, 8, step12.N_HEAD, step12.N_EMBD, step12.MAX_POS,
                      pos=step12.POS, eps=step12.EPS, halting_bias=step12.HALT_BIAS)
    library.load_state_dict(inline.state_dict())  # same submodule names: core.* and halt.*
    for model in (inline, library):
        torch.nn.init.constant_(model.halt.bias, 2.0)  # halt after a few passes, so the early stop matters
    calls = [[], []]
    handles = [m.core.block.register_forward_pre_hook(lambda _m, _a, c=c: c.append(1))
               for m, c in zip((inline, library), calls)]
    ids = torch.randint(0, step12.VOCAB, (2, 9))
    a, b = inline(ids, dynamic=dynamic), library(ids, dynamic=dynamic)
    for handle in handles:
        handle.remove()
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y)
    assert calls[0] == calls[1]
    if dynamic:
        assert len(calls[0]) == int(a[1].max()) < 8  # both stop where the slowest position halts
    else:
        assert len(calls[0]) == 8  # and both run to the cap without the early stop
    for out in (a, b):
        (out[0].square().mean() + (out[1] + out[2]).mean()).backward()
    for name, p in inline.named_parameters():
        torch.testing.assert_close(p.grad, library.get_parameter(name).grad)


def test_experiment_parameter_budgets():
    counts = {tag: sum(p.numel() for p in make().parameters()) for tag, make in step12.arms()}
    assert counts == {"classic-4": 201_747, "shared-2": 52_371, "shared-8": 52_371, "act-8": 52_436}
    assert counts["shared-2"] == counts["shared-8"]  # passes are free for a shared block
    assert counts["act-8"] - counts["shared-8"] == step12.N_EMBD + 1  # the halting unit


def test_fixed_arms_report_their_depth_and_keep_their_logits():
    ids = torch.randint(0, step12.VOCAB, (3, 5))
    gpt = GPT(step12.VOCAB, 2, 4, 16, 32)
    logits, steps, remainder = step12.Fixed(gpt)(ids, dynamic=True)  # dynamic is ignored
    torch.testing.assert_close(logits, gpt(ids))
    assert steps.shape == ids.shape and (steps == 2).all() and remainder is None
    arms = dict(step12.arms())
    assert arms["classic-4"]().depth == 4 and arms["shared-8"]().depth == 8


def test_random_start_positions_reach_the_models():
    model = dict(step12.arms())["act-8"]().eval()
    ids = torch.randint(3, step12.VOCAB, (2, 6))
    with torch.no_grad():
        step12.POS.offset = None
        plain = model(ids)[0]
        step12.POS.offset = torch.tensor([0, 6])
        shifted = model(ids)[0]
    step12.POS.offset = None
    assert not torch.allclose(plain, shifted)


def test_objective_is_the_scored_task_loss_plus_the_ponder_cost(cpu):
    x, y, scored, _ = batch(step12.TASKS[0])
    fixed = dict(step12.arms())["shared-8"]()
    task = F.cross_entropy(fixed(x)[0][scored], y[scored])
    torch.testing.assert_close(step12.objective(fixed, x, y, scored), task)  # no remainder: no ponder cost
    changed = y.clone()
    changed[~scored] = 3  # a target nobody scores never enters the loss
    torch.testing.assert_close(step12.objective(fixed, x, changed, scored), task)


def test_ponder_cost_reaches_the_halting_unit_through_the_remainder(cpu):
    """Eq. 14 through autograd: against the task loss alone, the objective adds
    -tau * sigmoid'(z_n) for every pass n before a position's last one."""
    x, y, scored, _ = batch(step12.TASKS[0])
    model = dict(step12.arms())["act-8"]()
    z = []
    handle = model.halt.register_forward_hook(lambda m, i, o: z.append(o.squeeze(-1)))
    logits, n, remainder = model(x)
    handle.remove()
    alone = torch.autograd.grad(F.cross_entropy(logits[scored], y[scored]), model.halt.bias,
                                retain_graph=True)[0]
    total = torch.autograd.grad(step12.objective(model, x, y, scored), model.halt.bias)[0]
    signal = torch.sigmoid(torch.stack(z, 1))
    before_the_last = torch.arange(1, 9)[None, :, None] < n.long()[:, None, :]
    expected = -step12.TAU * (signal * (1 - signal)).masked_fill(~before_the_last, 0).sum() / n.numel()
    torch.testing.assert_close((total - alone).squeeze(), expected, atol=1e-9, rtol=1e-4)
    assert alone.abs() > 0 and expected.abs() > 0


def test_report_splits_passes_by_target_and_labels_the_histogram(cpu):
    rng = torch.Generator().manual_seed(1)
    fixed = step12.Fixed(GPT(step12.VOCAB, 2, 4, 16, 64))
    token, seq, all_, scored, unscored, halt = step12.report(step12.TASKS[0], fixed, (3, 1), rng, greedy=False)
    assert 0.0 <= token <= 1.0 and seq is None
    assert all_ == scored == unscored == 2.0 and halt == {2: 1.0}
    act = step12.UniversalACT(step12.VOCAB, 4)
    torch.nn.init.constant_(act.halt.bias, 30.0)  # every position halts at once, scored or not
    *_, all_, scored, unscored, halt = step12.report(step12.TASKS[1], act, (2,), rng)
    assert all_ == scored == unscored == 1.0 and halt == {1: 1.0}
    assert step12.POS.offset is None  # evaluation starts every row at position 0


class Scripted(nn.Module):
    """Halts after five passes on positions with a target, after two elsewhere:
    the copy's scored positions are GO and the copy but its last token."""
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, idx, dynamic=False):
        half = (idx.shape[1] - 1) // 2
        steps = torch.full(idx.shape, 2.0)
        steps[:, half:2 * half] = 5.0
        self.calls += 1
        return torch.zeros(*idx.shape, 3 + step12.SYMBOLS), steps


def test_report_keeps_positions_with_and_without_a_target_apart(cpu):
    model = Scripted()
    token, seq, all_, scored, unscored, halt = step12.report(step12.TASKS[1], model, (4,), torch.Generator().manual_seed(3))
    assert scored == 5.0 and unscored == 2.0  # four scored and five unscored positions in a length-4 row
    assert all_ == pytest.approx((4 * 5 + 5 * 2) / 9) and {n: pytest.approx(p) for n, p in halt.items()} == {5: 4 / 9, 2: 5 / 9}
    assert seq == 0.0 and model.calls == 1 + 4  # one teacher-forced forward, then four decoded tokens


def test_every_arm_sees_the_same_rows_at_the_same_random_start(monkeypatch):
    import src.tasks

    monkeypatch.setattr(step12, "DEVICE", "cpu")
    monkeypatch.setattr(src.tasks, "N_ROWS", 8)  # keeps the final evaluation quick
    offsets = []
    handle = step12.POS.register_forward_pre_hook(lambda m, a: offsets.append(m.offset))
    try:
        for task in step12.TASKS:
            monkeypatch.setattr(task, "tests", task.tests[:1])
            seen, records = [], {}
            name = task.rows.__name__
            real = getattr(src.tasks, name)

            def recording(*a, **k):
                seen.append(real(*a, **k))
                return seen[-1]

            monkeypatch.setattr(task, "rows", recording)     # the training rows
            monkeypatch.setattr(src.tasks, name, recording)  # and the evaluation rows
            for tag, make in step12.arms():
                seen.clear()
                offsets.clear()
                records[tag] = (*step12.train_eval(make, 1337, 4, task),
                                [tuple(t.clone() for t in row) for row in seen], list(offsets))
            length = task.tests[0][-1]  # the one test size kept: `length` greedy decoding forwards
            for tag, (_, _, _, results, rows, offs) in records.items():
                assert len(rows) == 4 + 4 + 1  # four batches, four curve checks, one evaluation
                assert [o is None for o in offs] == [False, True] * 4 + [True] * (1 + length)
                for offset, row in zip(offs[0:8:2], rows[0:8:2]):  # each batch is seen at its own offset
                    assert torch.equal(offset, row[3])
                all_, scored, unscored = results[0][2:5]
                if tag == "act-8":
                    assert 1 <= scored <= 8 and 1 <= unscored <= 8 and 1 <= all_ <= 8
                else:
                    assert all_ == scored == unscored == float(tag[-1])
            for tag, (_, _, _, _, rows, _) in records.items():  # identical training and evaluation rows
                for row, reference in zip(rows, records["classic-4"][4]):
                    for t, t0 in zip(row, reference):
                        assert torch.equal(t, t0)
    finally:
        handle.remove()
