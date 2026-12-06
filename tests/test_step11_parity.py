import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import step11_universal as step11
from src.data import TokenData
from src.universal import UniversalGPT


@pytest.mark.parametrize(("steps", "step_encoding"), [(4, True), (8, True), (4, False)])
def test_teaching_and_library_logits_and_gradients_match(steps, step_encoding):
    config = (13, steps, 2, 16, 8, 0.1)
    inline = step11.UniversalGPT(*config, step_encoding=step_encoding)
    library = UniversalGPT(*config, step_encoding=step_encoding)
    library.load_state_dict(inline.state_dict())
    ids = torch.randint(0, 13, (2, 8))
    torch.manual_seed(42)
    a = inline(ids)
    torch.manual_seed(42)
    b = library(ids)
    torch.testing.assert_close(a, b)
    for out in (a, b):
        out.square().mean().backward()
    for name, p in inline.named_parameters():
        torch.testing.assert_close(p.grad, library.get_parameter(name).grad)


def test_real_training_path_pairs_batches_despite_different_dropout_draws(monkeypatch):
    class RecordingData(TokenData):
        def batch(self, source, *args, **kwargs):
            x, y = super().batch(source, *args, **kwargs)
            self.seen.append((source is self.train, x.clone(), y.clone()))
            return x, y

    monkeypatch.setattr(step11, "BLOCK_SIZE", 8)
    monkeypatch.setattr(step11, "N_EMBD", 16)
    data = RecordingData(torch.arange(300), split=0.5)
    records, rng_states = [], []
    for _, make_model in step11.arms(data.vocab_size):
        data.seen = []
        step11.train_eval(make_model, data, seed=1337, steps=4, batch_size=3, val_batches=3)
        records.append(data.seen)
        rng_states.append(torch.get_rng_state())
    assert not torch.equal(rng_states[1], rng_states[2])  # four vs eight dropout calls
    for seen in records:
        assert [split for split, _, _ in seen] == [True] * 4 + [False] * 3
        for (_, x, y), (_, ref_x, ref_y) in zip(seen, records[0]):
            assert torch.equal(x, ref_x)
            assert torch.equal(y, ref_y)
            assert torch.equal(y, x + 1)
