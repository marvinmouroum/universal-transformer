"""Property tests for src/tasks.py — is each task what it claims to be, and
does the scorer score it correctly?"""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.tasks import COPY, GO, LOOKUP, PAD, chain_walk, copy_accuracy, copy_rows, walk_accuracy  # noqa: E402


def test_rows_follow_their_own_shuffled_dictionary():
    x, y, scored, shift = chain_walk(64, 7, 5, 16, torch.Generator().manual_seed(0))
    assert x.shape == (64, 2 * 7 + 2 + 5) and not shift.any()
    for row, target, mask in zip(x, y, scored):
        pairs, walk = row[:14].tolist(), row[15:].tolist()  # 7 pairs, GO, then w0 .. w5
        successor = dict(zip(pairs[::2], pairs[1::2]))
        assert row[14] == GO and len(successor) == 7 and min(pairs) >= 3  # P distinct keys
        for a, b in zip(walk, walk[1:]):
            assert successor[a] == b  # every step of the walk is a dictionary lookup
        assert torch.equal(target[:-1], row[1:]) and target[-1] == PAD  # no target after wL
        assert mask.tolist() == [False] * 15 + [True] * 5 + [False]  # scored: w0 .. w4
    ascending = sum(row[0:14:2].tolist() == sorted(row[0:14:2].tolist()) for row in x)
    assert ascending < 8  # the dictionary is shuffled (7 keys: 1 row in 5,040 would be sorted)


def test_each_row_draws_its_own_symbols():
    x, _, _, _ = chain_walk(500, 5, 5, 16, torch.Generator().manual_seed(7))
    assert len({tuple(sorted(row[0:10:2].tolist())) for row in x}) > 400


def test_offsets_are_random_even_start_positions():
    _, _, _, shift = chain_walk(200, 5, 3, 16, torch.Generator().manual_seed(1), offsets=48)
    assert (shift % 2 == 0).all() and shift.min() == 0 and shift.max() == 2 * 48 - 2
    assert len(set(shift.tolist())) > 20


def test_dictionary_needs_enough_symbols():
    with pytest.raises(ValueError, match="17 pairs"):
        chain_walk(4, 17, 2, 16, torch.Generator().manual_seed(6))


def solver(pairs, length, symbols, constant=None, wrong_at=None):
    """A perfect lookup solver as the `forward(x, dynamic)` walk_accuracy expects.
    It reads the dictionary from the context, so it also answers the shorter
    prompts of greedy decoding. `wrong_at` names the walk index it gets wrong."""
    def forward(x, dynamic):
        assert (x[:, 2 * pairs] == GO).all()
        keys, values = x[:, 0:2 * pairs:2], x[:, 1:2 * pairs:2]
        answer = values.gather(1, (x[:, :, None] == keys[:, None, :]).float().argmax(-1))
        if constant is not None:
            answer = torch.full_like(answer, constant)
        if wrong_at is not None and x.shape[1] >= 2 * pairs + 2 + wrong_at:
            right = answer[:, 2 * pairs + 1 + wrong_at]
            answer[:, 2 * pairs + 1 + wrong_at] = torch.where(right == keys[:, 0], keys[:, 1], keys[:, 0])
        logits = torch.zeros(*x.shape, 3 + symbols)
        return logits.scatter_(-1, answer[..., None], 100.0), torch.full(x.shape, float(length))
    return forward


@pytest.mark.parametrize(("pairs", "length"), [(5, 5), (3, 1), (16, 20)])
def test_scorer_gives_a_perfect_solver_one_hundred_percent(pairs, length):
    token, seq, steps, scored = walk_accuracy(solver(pairs, length, 16), pairs, length, 16,
                                              torch.Generator().manual_seed(2))
    assert token == 1.0 and seq == 1.0
    assert steps.shape == (1024, 2 * pairs + 2 + length) and (steps == length).all()
    assert scored.sum() == 1024 * length and not scored[:, :2 * pairs + 1].any()  # the walk but wL
    token, seq, _, _ = walk_accuracy(solver(pairs, length, 16), pairs, length, 16,
                                     torch.Generator().manual_seed(2), greedy=False)
    assert token == 1.0 and seq is None


def test_scorer_fails_a_constant_guess():
    token, seq, _, _ = walk_accuracy(solver(5, 5, 16, constant=3), 5, 5, 16, torch.Generator().manual_seed(3))
    assert seq < 0.05 and token < 0.25  # right only where the guess is the successor;
    # a walk stuck on that symbol is the rare exact hit


def test_one_wrong_step_fails_the_whole_sequence():
    """All other tokens right: 80% token accuracy, no exact sequence."""
    token, seq, _, _ = walk_accuracy(solver(5, 5, 16, wrong_at=2), 5, 5, 16, torch.Generator().manual_seed(4))
    assert seq == 0.0 and pytest.approx(token, abs=0.01) == 4 / 5


def test_copy_rows_are_a_random_string_then_go_then_the_same_string():
    x, y, scored, shift = copy_rows(64, 5, 16, torch.Generator().manual_seed(8), offsets=48)
    assert x.shape == (64, 11) and (shift % 2 == 0).all() and shift.max() <= 94
    for row, target, mask in zip(x, y, scored):
        string = row[:5].tolist()
        assert row[5] == GO and row[6:].tolist() == string and min(string) >= 3
        assert torch.equal(target[:-1], row[1:]) and target[-1] == PAD
        assert mask.tolist() == [False] * 5 + [True] * 5 + [False]  # GO and the copy but its last token


def copy_solver(length, symbols, constant=None, wrong_at=None):
    """A perfect copy solver as the `forward(x, dynamic)` the scorer expects:
    the k-th generated token is w_k, read from the string at the front."""
    def forward(x, dynamic):
        idx = ((torch.arange(x.shape[1]) - length) % length)[None, :].expand(x.shape[0], -1)
        answer = x[:, :length].gather(1, idx)
        if constant is not None:
            answer = torch.full_like(answer, constant)
        if wrong_at is not None and x.shape[1] >= length + 2 + wrong_at:
            answer[:, length + 1 + wrong_at] = (answer[:, length + 1 + wrong_at] + 1) % symbols
        logits = torch.zeros(*x.shape, 3 + symbols)
        return logits.scatter_(-1, answer[..., None], 100.0), torch.full(x.shape, float(length))
    return forward


@pytest.mark.parametrize("length", [1, 5, 30])
def test_copy_scorer_gives_a_perfect_solver_one_hundred_percent(length):
    token, seq, steps, scored = copy_accuracy(copy_solver(length, 16), length, 16,
                                              torch.Generator().manual_seed(9))
    assert token == 1.0 and seq == 1.0
    assert steps.shape == (1024, 2 * length + 1) and (steps == length).all()
    assert scored.sum() == 1024 * length and scored[:, length].all()  # GO is the first scored position


def test_copy_scorer_fails_a_constant_guess_and_one_wrong_step():
    rng = torch.Generator().manual_seed(10)
    token, seq, _, _ = copy_accuracy(copy_solver(5, 16, constant=3), 5, 16, rng)
    assert seq < 0.05 and token < 0.25
    token, seq, _, _ = copy_accuracy(copy_solver(5, 16, wrong_at=2), 5, 16, rng)
    assert seq == 0.0 and pytest.approx(token, abs=0.01) == 4 / 5


def test_tasks_delegate_to_their_generator_and_scorer():
    rng = torch.Generator().manual_seed(11)
    assert LOOKUP.sample(4, 16, rng, offsets=48)[0].shape[1] == 2 * 5 + 2 + 5  # the training sizes
    assert COPY.sample(4, 16, rng)[0].shape[1] == 2 * 5 + 1
    assert LOOKUP.label((5, 5)) == "pairs  5 length  5" and COPY.label((30,)) == "length 30"
    assert [t.name for t in (LOOKUP, COPY)] == ["lookup", "copy"]
    for task, forward, size in ((LOOKUP, solver(3, 1, 16), (3, 1)), (COPY, copy_solver(2, 16), (2,))):
        via_task, direct = task.evaluate(forward, size, 16, rng), task.score(forward, *size, 16, rng)
        assert via_task[:2] == direct[:2] == (1.0, 1.0)  # a swapped size could not score a perfect 1.0
        for t, t0 in zip(via_task[2:], direct[2:]):
            assert torch.equal(t, t0)


def test_scorer_passes_steps_through_and_may_halt_early_while_decoding():
    calls = []

    def forward(x, dynamic):
        calls.append((tuple(x.shape), dynamic, x.device.type))
        logits, steps = solver(4, 2, 16)(x, dynamic)
        return logits, steps * 2

    _, _, steps, scored = walk_accuracy(forward, 4, 2, 16, torch.Generator().manual_seed(5), device="cpu")
    assert (steps == 4).all() and scored.sum() == 1024 * 2  # the teacher-forced matrix and mask come back
    assert calls == [((1024, 12), False, "cpu"), ((1024, 10), True, "cpu"),  # the full row,
                     ((1024, 11), True, "cpu")]  # then the growing prompts 2*4+2, +1
