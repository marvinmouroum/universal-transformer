import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import step11_universal as step11
from src.data import TokenData
from src.gpt import GPT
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


def test_experiment_parameter_budgets():
    counts = {tag: sum(p.numel() for p in make().parameters())
              for tag, make in step11.arms(65)}
    assert counts == {
        "classic-4": 841_281, "classic-1": 247_617,
        "shared-4+step": 248_641, "shared-8+step": 248_641, "shared-4": 247_617,
        **{f"wide-{t}": 836_817 for t in (1, 2, 4, 8)}, "wide-8+step": 838_801,
    }
    for t in (1, 2, 4, 8):
        model = step11.UniversalGPT(65, t, 8, 248, 256, 0.1)
        assert sum(p.numel() for p in model.parameters()) == counts["wide-8+step"]


def test_wide_one_pass_without_signal_is_one_block_gpt():
    torch.manual_seed(123)
    gpt = GPT(65, 1, 8, 248, 256, 0.1).eval()
    torch.manual_seed(123)
    shared = dict(step11.arms(65))["wide-1"]().eval()
    assert shared.block.attn.d_head == 31
    assert shared.n_steps == 1 and shared.step is None
    ids = torch.arange(8).view(2, 4)
    with torch.no_grad():
        torch.testing.assert_close(shared(ids), gpt(ids))


def test_real_training_path_pairs_batches_despite_different_dropout_draws(monkeypatch):
    class RecordingData(TokenData):
        def batch(self, source, *args, **kwargs):
            x, y = super().batch(source, *args, **kwargs)
            self.seen.append((source is self.train, x.clone(), y.clone()))
            return x, y

    monkeypatch.setattr(step11, "BLOCK_SIZE", 8)
    monkeypatch.setattr(step11, "N_EMBD", 16)
    data = RecordingData(torch.arange(300), split=0.5)
    records, rng_states = {}, {}
    for tag, make_model in step11.arms(data.vocab_size):
        data.seen = []
        step11.train_eval(make_model, data, seed=1337, steps=4, batch_size=3, val_batches=3)
        records[tag] = data.seen
        rng_states[tag] = torch.get_rng_state()
    assert not torch.equal(rng_states["shared-4+step"], rng_states["shared-8+step"])
    for seen in records.values():
        assert [split for split, _, _ in seen] == [True] * 4 + [False] * 3
        for (_, x, y), (_, ref_x, ref_y) in zip(seen, records["classic-4"]):
            assert torch.equal(x, ref_x)
            assert torch.equal(y, ref_y)
            assert torch.equal(y, x + 1)
