from types import SimpleNamespace

import pytest
import torch

from src.generator import DecodeConfig, LLMEngine, ModelConfig


class DummyTokenizer:
    """Minimal tokenizer stub with left-padding support for fast offline unit tests."""

    def __init__(self, eos_token_id: int = 0, pad_token_id: int = 0):
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.padding_side = "left"

    def __call__(self, texts: list[str], return_tensors: str = "pt", padding: bool = True):
        encoded = [[(ord(ch) % 5) + 1 for ch in t] or [1] for t in texts]
        max_len = max(len(seq) for seq in encoded)
        input_ids = []
        attention_mask = []
        for seq in encoded:
            pad_len = max_len - len(seq)
            input_ids.append([self.pad_token_id] * pad_len + seq)
            attention_mask.append([0] * pad_len + [1] * len(seq))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

    def batch_decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> list[str]:
        results = []
        for row in token_ids.tolist():
            if skip_special_tokens:
                row = [tok for tok in row if tok not in {self.eos_token_id, self.pad_token_id}]
            results.append(" ".join(str(tok) for tok in row))
        return results


class DummyCausalLM(torch.nn.Module):
    """Tiny deterministic CausalLM stub to test KV-cached sampling, EOS, and beam delegation."""

    def __init__(self, vocab_size: int = 8, fixed_logits: torch.Tensor | None = None, eos_step_per_row: list[int] | None = None):
        super().__init__()
        self.dummy_param = torch.nn.Parameter(torch.zeros(1))
        self.vocab_size = vocab_size
        self.fixed_logits = fixed_logits
        self.eos_step_per_row = eos_step_per_row
        self.forward_calls = 0
        self.generate_kwargs = None

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=True):
        batch_size, seq_len = input_ids.shape
        step = 0 if past_key_values is None else past_key_values["step"] + 1

        if self.fixed_logits is not None:
            last_logits = self.fixed_logits.unsqueeze(0).expand(batch_size, -1).clone()
        else:
            last_logits = torch.linspace(0.1, 1.0, self.vocab_size).unsqueeze(0).expand(batch_size, -1).clone()

        if self.eos_step_per_row is not None:
            for row_idx, eos_step in enumerate(self.eos_step_per_row):
                if step >= eos_step:
                    last_logits[row_idx] = -1e9
                    last_logits[row_idx, 0] = 100.0  # force EOS (token 0)
                else:
                    last_logits[row_idx, 0] = -1e9  # prevent early EOS

        logits = last_logits.unsqueeze(1).expand(batch_size, seq_len, self.vocab_size)
        self.forward_calls += 1
        return SimpleNamespace(logits=logits, past_key_values={"step": step})

    def generate(self, input_ids, **kwargs):
        self.generate_kwargs = kwargs
        new_tokens = torch.full((input_ids.size(0), 2), 3, dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, new_tokens], dim=1)


# ---------------------------------------------------------------------------
# Top-k filtering
# ---------------------------------------------------------------------------

def test_top_k_filter_keeps_exact_k_tokens():
    logits = torch.tensor([[1.0, 5.0, 2.0, 4.0, 3.0]])
    cfg = DecodeConfig(method="top_k", k=2)
    filtered = cfg._top_k_filter(logits)

    finite_mask = torch.isfinite(filtered[0])
    assert finite_mask.tolist() == [False, True, False, True, False]
    assert torch.allclose(filtered[0, finite_mask], torch.tensor([5.0, 4.0]))


def test_top_k_filter_handles_noop_and_k_larger_than_vocab():
    logits = torch.tensor([[1.0, 2.0, 3.0]])

    assert torch.equal(DecodeConfig(method="top_k", k=0)._top_k_filter(logits), logits)
    assert torch.equal(DecodeConfig(method="top_k", k=None)._top_k_filter(logits), logits)
    assert torch.equal(DecodeConfig(method="top_k", k=100)._top_k_filter(logits), logits)


# ---------------------------------------------------------------------------
# Nucleus (top-p) filtering
# ---------------------------------------------------------------------------

def test_top_p_filter_keeps_minimal_nucleus_crossing_p():
    # Probabilities: [0.50, 0.30, 0.15, 0.05]
    probs = torch.tensor([[0.50, 0.30, 0.15, 0.05]])
    logits = torch.log(probs)

    # p=0.75 -> cumulative [0.50, 0.80, ...] -> keep indices 0 and 1
    filtered = DecodeConfig(method="top_p", p=0.75)._top_p_filter(logits)
    assert torch.isfinite(filtered[0]).tolist() == [True, True, False, False]

    # p=0.85 -> cumulative [0.50, 0.80, 0.95, ...] -> keep indices 0, 1, 2
    filtered_wide = DecodeConfig(method="top_p", p=0.85)._top_p_filter(logits)
    assert torch.isfinite(filtered_wide[0]).tolist() == [True, True, True, False]


def test_top_p_filter_always_keeps_at_least_one_token_per_batch_item():
    # Row 0: peaked distribution (top-1 prob = 0.90 > p=0.50) -> still keeps index 2
    # Row 1: flatter distribution -> keeps top 2 tokens
    probs = torch.tensor(
        [
            [0.05, 0.03, 0.90, 0.02],
            [0.35, 0.35, 0.20, 0.10],
        ]
    )
    logits = torch.log(probs)
    filtered = DecodeConfig(method="top_p", p=0.50)._top_p_filter(logits)

    assert torch.isfinite(filtered[0]).tolist() == [False, False, True, False]
    assert torch.isfinite(filtered[1]).tolist() == [True, True, False, False]


def test_top_p_filter_validation_and_noop():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    assert torch.equal(DecodeConfig(method="top_p", p=1.0)._top_p_filter(logits), logits)
    assert torch.equal(DecodeConfig(method="top_p", p=None)._top_p_filter(logits), logits)

    with pytest.raises(ValueError, match="top_p must be in"):
        DecodeConfig(method="top_p", p=0.0)._top_p_filter(logits)
    with pytest.raises(ValueError, match="top_p must be in"):
        DecodeConfig(method="top_p", p=-0.2)._top_p_filter(logits)


# ---------------------------------------------------------------------------
# Temperature & token sampling
# ---------------------------------------------------------------------------

def test_sample_next_token_validates_temperature():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="temperature"):
        DecodeConfig(method="temperature", t=0.0).sample_next_token(logits)
    with pytest.raises(ValueError, match="temperature"):
        DecodeConfig(method="temperature", t=-1.0).sample_next_token(logits)


def test_sample_next_token_pure_sampling_ignores_temperature():
    torch.manual_seed(0)
    logits = torch.tensor([[0.0, 1.0, 2.0]])
    # Even with invalid t=0, pure_sampling overrides t=1.0
    cfg = DecodeConfig(method="pure_sampling", t=0.0)
    next_ids = cfg.sample_next_token(logits)
    assert next_ids.shape == (1, 1)


def test_sample_next_token_respects_top_k_and_top_p_support():
    torch.manual_seed(42)
    logits = torch.tensor([[0.0, 10.0, 9.0, 0.0, 0.0]])

    cfg_k = DecodeConfig(method="top_k", k=2)
    samples_k = {cfg_k.sample_next_token(logits).item() for _ in range(30)}
    assert samples_k.issubset({1, 2})

    cfg_p = DecodeConfig(method="top_p", p=0.5)
    samples_p = {cfg_p.sample_next_token(logits).item() for _ in range(30)}
    assert samples_p == {1}


# ---------------------------------------------------------------------------
# LLMEngine end-to-end generation (offline with stubs)
# ---------------------------------------------------------------------------

def test_engine_rejects_unknown_method_and_invalid_beams():
    engine = LLMEngine(ModelConfig("stub"), tokenizer=DummyTokenizer(), model=DummyCausalLM())

    with pytest.raises(ValueError, match="Unknown method"):
        engine.generate(["hello"], DecodeConfig(method="invalid_method"))

    with pytest.raises(ValueError, match="num_beams"):
        engine.generate(["hello"], DecodeConfig(method="beam_search", num_beams=0))


def test_engine_seed_reproducibility_for_sampling():
    engine = LLMEngine(ModelConfig("stub"), tokenizer=DummyTokenizer(), model=DummyCausalLM())
    cfg = DecodeConfig(method="top_p", p=0.9, max_new_tokens=6, seed=123)

    out_a = engine.generate(["hi", "hello world"], cfg)
    out_b = engine.generate(["hi", "hello world"], cfg)
    assert out_a == out_b


def test_engine_early_stops_when_all_batch_items_hit_eos():
    # Row 0 hits EOS on step 1, row 1 hits EOS on step 3 -> loop stops after 4 steps (< max_new_tokens=10)
    model = DummyCausalLM(eos_step_per_row=[1, 3])
    engine = LLMEngine(ModelConfig("stub"), tokenizer=DummyTokenizer(eos_token_id=0), model=model)
    cfg = DecodeConfig(method="temperature", t=1.0, max_new_tokens=10, seed=7)

    outputs = engine.generate(["a", "ab"], cfg)
    assert len(outputs) == 2
    # Prefill (1 call) + 3 decode steps before all rows are finished on step 3 (4th token is EOS for row 1)
    assert model.forward_calls == 4


def test_engine_delegates_greedy_and_beam_search_to_model_generate():
    model = DummyCausalLM()
    engine = LLMEngine(ModelConfig("stub"), tokenizer=DummyTokenizer(), model=model)

    engine.generate(["hello"], DecodeConfig(method="greedy", max_new_tokens=5, num_beams=8))
    assert model.generate_kwargs["do_sample"] is False
    assert model.generate_kwargs["num_beams"] == 1

    engine.generate(["hello"], DecodeConfig(method="beam_search", max_new_tokens=5, num_beams=4))
    assert model.generate_kwargs["do_sample"] is False
    assert model.generate_kwargs["num_beams"] == 4
