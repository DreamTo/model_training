from __future__ import annotations

import torch

from minigpt_lab.models.minigpt import GPT, GPTConfig


def test_forward_shapes() -> None:
    cfg = GPTConfig(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (4, cfg.block_size))
    logits, loss = model(x, x)
    assert logits.shape == (4, cfg.block_size, cfg.vocab_size)
    assert loss is not None
