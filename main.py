import argparse

from src.generator import DecodeConfig, LLMEngine, ModelConfig, VALID_METHODS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LLM text generation with nucleus, top-k, temperature, greedy, or beam search decoding."
    )
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-Base", help="HuggingFace model ID")
    parser.add_argument(
        "--method",
        default="top_p",
        choices=sorted(VALID_METHODS),
        help="Decoding strategy",
    )
    parser.add_argument("--prompt", default="Once upon a time,", help="Input prompt")
    parser.add_argument("--max-new-tokens", type=int, default=100, help="Maximum tokens to generate")
    parser.add_argument("--t", type=float, default=1.0, help="Sampling temperature (> 0)")
    parser.add_argument("--k", type=int, default=40, help="Top-k cutoff")
    parser.add_argument("--p", type=float, default=0.95, help="Nucleus (top-p) probability mass")
    parser.add_argument("--num-beams", type=int, default=4, help="Beam width for beam_search")
    parser.add_argument("--seed", type=int, default=44, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = LLMEngine(ModelConfig(model_id=args.model))
    decode_config = DecodeConfig(
        method=args.method,
        max_new_tokens=args.max_new_tokens,
        t=args.t,
        k=args.k,
        p=args.p,
        num_beams=args.num_beams,
        seed=args.seed,
    )
    outputs = engine.generate(text_list=[args.prompt], dcfg=decode_config)
    for text in outputs:
        print(text)


if __name__ == "__main__":
    main()
