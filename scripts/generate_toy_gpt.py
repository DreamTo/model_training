from __future__ import annotations

import argparse
from pathlib import Path

import torch

from minigpt_lab.device import pick_device
from minigpt_lab.models.minigpt import GPT, GPTConfig

root = Path(__file__).resolve().parents[1]


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    missing = sorted({c for c in text if c not in stoi})
    if missing:
        raise ValueError(f"prompt has out-of-vocab chars: {missing!r}")
    return [stoi[c] for c in text]


def decode(tokens: list[int], itos: dict[int, str]) -> str:
    return "".join(itos[t] for t in tokens)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/toy_gpt.pt")
    parser.add_argument("--prompt", type=str, default="T")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=20)
    args = parser.parse_args()

    device = pick_device()
    ckpt_path = root / args.ckpt
    payload = torch.load(ckpt_path, map_location="cpu")
    cfg = GPTConfig(**payload["config"])
    model = GPT(cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()

    stoi = payload["stoi"]
    itos = payload["itos"]
    idx = torch.tensor([encode(args.prompt, stoi)], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )[0].tolist()
    print(decode(out, itos))


if __name__ == "__main__":
    main()
