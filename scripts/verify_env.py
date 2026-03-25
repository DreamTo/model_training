from __future__ import annotations

import sys

import torch

from minigpt_lab.device import pick_device
from minigpt_lab.models.minigpt import GPT, GPTConfig


def main() -> None:
    device = pick_device()
    print(f"python={sys.version.split()[0]}")
    print(f"torch={torch.__version__}")
    print(f"device={device}")
    print(f"cuda={torch.cuda.is_available()}")
    mps_backend = getattr(torch.backends, "mps", None)
    print(f"mps={bool(mps_backend and mps_backend.is_available())}")

    cfg = GPTConfig(
        vocab_size=64, block_size=32, n_layer=2, n_head=2, n_embd=64, dropout=0.0
    )
    model = GPT(cfg).to(device)
    x = torch.randint(0, cfg.vocab_size, (4, 16), device=device)
    logits, loss = model(x, x)
    print(f"logits={tuple(logits.shape)} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
