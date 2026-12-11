# Decoding Strategies in Causal LLMs: Nucleus Sampling vs. Top-k, Temperature & Beam Search

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![Tests](https://img.shields.io/badge/pytest-16%20passing-16A34A?logo=pytest&logoColor=white)](tests/)

An empirical reproduction and cross-generation study of **neural text degeneration** (Holtzman et al., 2019 — *The Curious Case of Neural Text Degeneration*), built around a custom **batched, KV-cached decoding engine** in PyTorch. The project compares **Temperature**, **Top-k**, **Nucleus (Top-p)**, and **Beam Search** decoding across two open-weight base language models six years apart: **`gpt2-large`** (774M, 2019) and **`Qwen/Qwen3-0.6B-Base`** (0.6B, 2025).

---

## Key Findings

- **Generational gap in text degeneration:** `gpt2-large` suffers from heavy suffix looping across all decoding sweeps (**37.5%–75.0%** repeat rate), whereas `Qwen3-0.6B-Base` achieves **0.0% suffix looping** across every stochastic setting—only degenerating under **greedy decoding (`k = 1`, 25.0% looping)**.
- **Sharp coherence collapse above `t = 1.0`:** Raising temperature from `t = 1.0` to `t = 1.2` triggers a >25× perplexity explosion on both models (`gpt2-large`: **9.09 → 510.98**, `Qwen3-0.6B-Base`: **23.81 → 613.27**).
- **Smooth perplexity calibration under truncation sampling:** Both Top-k (`k = 1 → 640`) and Nucleus Top-p (`p = 0.85 → 0.99`) provide smooth, predictable perplexity control on `Qwen3-0.6B-Base` (`2.04 → 18.63` and `9.90 → 23.76`) while maintaining stable, low Self-BLEU-4 (`0.018–0.029`).
- **Beam search diversity dip:** Expanding beam width to `B = 4–8` depresses distinct word trigrams on both models (`gpt2-large`: **68.6 → 58.6**, `Qwen3`: **66.5 → 60.3**), confirming beam search's bias toward safer, lower-variety phrasing.

---

## Experimental Results & Visuals

### 1. Perplexity Calibration Across Decoding Strategies
![Perplexity calibration curves across temperature, top-k, and top-p](assets/perplexity_curves.png)

> Continuation perplexity increases monotonically with candidate pool size (`k`, `p`) on `Qwen3-0.6B-Base`, while temperature scaling remains tame through `t = 1.0` before collapsing past `t = 1.2` (shown on a log y-axis).

### 2. Degeneration (Suffix Looping) & Lexical Diversity
![Repetition rate and Self-BLEU-4 across decoding strategies](assets/repetition_and_diversity.png)

> Even on a modern base model (`Qwen3-0.6B-Base`), deterministic greedy decoding (`k = 1`) still induces 25% suffix repetition, whereas any stochastic truncation (`k ≥ 10`, `p ∈ [0.85, 0.99]`) eliminates looping completely while keeping Self-BLEU-4 below `0.03`.

### 3. Perplexity vs. Diversity Trade-off Landscape
![Perplexity versus Self-BLEU-4 trade-off landscape](assets/quality_diversity_tradeoff.png)

> Mapping continuation perplexity against Self-BLEU-4 (with marker size encoding repetition rate) highlights `Qwen3-0.6B-Base`'s tight, low-variance Pareto frontier compared to `gpt2-large`'s high sensitivity to hyperparameters.

### 4. Beam Search Width Effects (`B = 1` to `16`)
![Beam search width effects on length, distinct trigrams, and early stopping](assets/beam_width_effects.png)

> Moderate beam widths (`B = 4–8`) lower distinct word trigrams across both architectures. `Qwen3-0.6B-Base` consistently generates full 100-token continuations (`0%` early stop), while `gpt2-large` occasionally terminates early (`12.5%` at `B = 2, 8`) and shortens to `84.5` tokens at `B = 4`.

---

## Quantitative Summary

### Representative Sampling Configurations (`N = 8` OpenWebText prompts, `max_new_tokens = 100`)

| Decoding Method | Setting | `gpt2-large` PPL | `gpt2-large` Repeat | `gpt2-large` Self-BLEU ↓ | `Qwen3-0.6B` PPL | `Qwen3-0.6B` Repeat | `Qwen3-0.6B` Self-BLEU ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Greedy (`top_k`) | `k = 1` | 5.43 | 75.0% | 0.125 | 2.04 | 25.0% | 0.024 |
| Temperature | `t = 0.7` | 11.01 | 62.5% | 0.042 | 4.93 | 0.0% | 0.030 |
| Temperature | `t = 1.0` | 9.09 | 62.5% | 0.049 | 23.81 | 0.0% | 0.022 |
| Temperature | `t = 1.2` | 510.98 | 37.5% | 0.088 | 613.27 | 0.0% | 0.015 |
| Top-k | `k = 40` | 6.06 | 50.0% | 0.026 | 8.23 | 0.0% | 0.029 |
| Top-k | `k = 160` | 8.50 | 37.5% | 0.026 | 12.63 | 0.0% | 0.020 |
| Nucleus (`top_p`) | `p = 0.90` | 9.01 | 62.5% | 0.008 | 11.32 | 0.0% | 0.021 |
| Nucleus (`top_p`) | `p = 0.95` | 16.20 | 75.0% | 0.102 | 16.81 | 0.0% | 0.019 |
| Nucleus (`top_p`) | `p = 0.97` | 9.82 | 37.5% | 0.097 | 19.47 | 0.0% | 0.020 |

### Beam Search Sweep (`B ∈ {1, 2, 4, 8, 16}`)

| Beam Width (`B`) | `gpt2-large` Avg Tokens | `gpt2-large` Distinct 3-grams ↑ | `gpt2-large` Early Stop | `Qwen3-0.6B` Avg Tokens | `Qwen3-0.6B` Distinct 3-grams ↑ | `Qwen3-0.6B` Early Stop |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (Greedy) | 90.0 | 68.6 | 0.0% | 100.0 | 66.5 | 0.0% |
| 2 | 89.6 | 69.4 | 12.5% | 100.0 | 69.8 | 0.0% |
| 4 | 84.5 | 58.6 | 0.0% | 100.0 | 61.9 | 0.0% |
| 8 | 89.6 | 59.8 | 12.5% | 100.0 | 60.3 | 0.0% |
| 16 | 90.0 | 60.4 | 0.0% | 100.0 | 69.4 | 0.0% |

<details>
<summary>View complete sweep CSV tables (30 sampling configurations across both models)</summary>

Full raw experiment outputs are stored in [`results/`](results/):
- [`results/results_main__gpt2-large.csv`](results/results_main__gpt2-large.csv)
- [`results/results_main__Qwen__Qwen3-0.6B-Base.csv`](results/results_main__Qwen__Qwen3-0.6B-Base.csv)
- [`results/results_beam__gpt2-large.csv`](results/results_beam__gpt2-large.csv)
- [`results/results_beam__Qwen__Qwen3-0.6B-Base.csv`](results/results_beam__Qwen__Qwen3-0.6B-Base.csv)

</details>

---

## Decoding Engine Architecture

The core engine in [`src/generator.py`](src/generator.py) implements batched, left-padded generation with incremental **KV-caching** (`past_key_values`), per-sequence EOS tracking, and six decoding modes (`greedy`, `beam_search`, `pure_sampling`, `temperature`, `top_k`, `top_p`):

```mermaid
flowchart LR
    P["Batched Prompts"] --> T["Left-Padded Tokenizer"]
    T --> D{"DecodeConfig.method"}
    D -- "greedy / beam_search" --> HF["HF model.generate (do_sample=False)"]
    D -- "temperature / top_k / top_p / pure_sampling" --> PF["Prefill Forward Pass (KV Cache)"]
    PF --> L["Token Step: Temperature → Top-k / Top-p Filter → Multinomial"]
    L --> EOS{"All sequences hit EOS or max_new_tokens?"}
    EOS -- "No" --> KV["Incremental Forward (1 token + KV Cache)"] --> L
    EOS -- "Yes" --> DEC["Batch Decode (skip_special_tokens=True)"]
    HF --> DEC
```

---

## Project Structure

```text
.
├── README.md
├── pyproject.toml                       # Project metadata, dependencies & pytest config
├── main.py                              # CLI entrypoint for text generation
├── src/
│   ├── __init__.py
│   ├── generator.py                     # ModelConfig, DecodeConfig & KV-cached LLMEngine
│   └── metrics.py                       # Repetition detection, distinct trigrams & Self-BLEU
├── scripts/
│   └── generate_plots.py                # Reproducible script generating all figures in assets/
├── notebooks/
│   ├── main_gpt2.ipynb                  # OpenWebText evaluation sweep for gpt2-large
│   ├── main_qwen.ipynb                  # OpenWebText evaluation sweep for Qwen3-0.6B-Base
│   └── plots.ipynb                      # Exploratory comparative notebook
├── results/
│   ├── results_main__gpt2-large.csv
│   ├── results_main__Qwen__Qwen3-0.6B-Base.csv
│   ├── results_beam__gpt2-large.csv
│   └── results_beam__Qwen__Qwen3-0.6B-Base.csv
├── assets/                              # Publication-quality charts rendered in this README
├── tests/
│   ├── test_generator.py                # Unit tests for top-k, top-p, temperature, seeding & EOS
│   └── test_metrics.py                  # Unit tests for suffix repetition, trigrams & Self-BLEU
└── practice_codes/                      # Progressive standalone decoding walkthroughs (1–5)
```

---

## Quick Start

### 1. Install dependencies
```bash
uv sync --all-groups
```

### 2. Run text generation from the CLI
```bash
uv run python main.py \
  --model Qwen/Qwen3-0.6B-Base \
  --method top_p \
  --p 0.95 \
  --max-new-tokens 100 \
  --prompt "Once upon a time," \
  --seed 44
```

### 3. Reproduce README visuals from saved results
```bash
uv run python scripts/generate_plots.py
```

### 4. Run the test suite
All tests run offline in seconds using lightweight mock model/tokenizer stubs (no model downloads required):
```bash
uv run pytest -v
```

---

## Methodology & Limitations

- **Prompts:** First paragraphs sampled from `dylanebert/openwebtext` (streaming split, `seed = 44`), truncated to 1–40 GPT-2 tokens.
- **Metrics:**
  - *Continuation Perplexity:* Model's own fp32 perplexity evaluated strictly on generated continuation tokens (`ctx_len - 1` onward).
  - *Suffix Repetition Rate:* Fraction of outputs ending in any word/punctuation $n$-gram ($n \in [2, 20]$) repeated $\ge 3$ consecutive times.
  - *Self-BLEU-4:* Pairwise `sacrebleu` sentence score across generated continuations (lower indicates greater cross-sample diversity).
  - *Early-Stop Rate (Beam Search):* Fraction of continuations terminating in `< 20%` of `max_new_tokens` (`< 20` tokens).
- **Compute Budget:** Sweeps were executed under a 6 GB VRAM constraint (`N = 8` prompts per configuration, `max_new_tokens = 100`, `microbatch = 8`), so individual point estimates carry small-sample variance (particularly visible on `gpt2-large`'s Self-BLEU spikes).

## References

- Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2019). *The Curious Case of Neural Text Degeneration*. ICLR 2020. [arXiv:1904.09751](https://arxiv.org/abs/1904.09751)
