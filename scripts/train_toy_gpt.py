from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from minigpt_lab.device import pick_device
from minigpt_lab.models.minigpt import GPT, GPTConfig

root = Path(__file__).resolve().parents[1]


TEXT = (
    "To be, or not to be, that is the question:\n"
    "Whether 'tis nobler in the mind to suffer\n"
    "The slings and arrows of outrageous fortune,\n"
    "Or to take arms against a sea of troubles\n"
    "And by opposing end them.\n"
)


def build_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[c] for c in text]


def decode(tokens: list[int], itos: dict[int, str]) -> str:
    return "".join(itos[t] for t in tokens)


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(0, data.size(0) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
    eval_iters: int,
) -> float:
    model.eval()
    losses = []
    for _ in range(eval_iters):
        xb, yb = get_batch(data, batch_size, block_size, device)
        _, loss = model(xb, yb)
        losses.append(loss.item())
    model.train()
    return float(sum(losses) / max(len(losses), 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_layer", type=int, default=2)
    parser.add_argument("--n_head", type=int, default=2)
    parser.add_argument("--n_embd", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_iters", type=int, default=400)
    parser.add_argument("--eval_interval", type=int, default=50)
    parser.add_argument("--eval_iters", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", type=str, default="checkpoints/toy_gpt.pt")
    parser.add_argument("--prompt", type=str, default="To be")
    parser.add_argument("--sample_tokens", type=int, default=200)
    args = parser.parse_args()

    torch.manual_seed(1337)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    device = pick_device()

    stoi, itos = build_vocab(TEXT)
    data = torch.tensor(encode(TEXT, stoi), dtype=torch.long)

    cfg = GPTConfig(
        vocab_size=len(stoi),
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        bias=True,
    )
    model = GPT(cfg).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    run_dir = root / "runs" / time.strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(log_dir=str(run_dir))
    writer.add_text("config", str(cfg))
    writer.add_text("device", str(device))

    t0 = time.time()
    for it in range(1, args.max_iters + 1):
        xb, yb = get_batch(data, args.batch_size, args.block_size, device)
        _, loss = model(xb, yb)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()

        if it % 10 == 0:
            writer.add_scalar("train/loss", loss.item(), it)

        if it % args.eval_interval == 0 or it == 1:
            val_loss = estimate_loss(
                model, data, args.batch_size, args.block_size, device, args.eval_iters
            )
            elapsed = time.time() - t0
            tok_s = (it * args.batch_size * args.block_size) / max(elapsed, 1e-9)
            writer.add_scalar("eval/loss", val_loss, it)
            writer.add_scalar("perf/tokens_per_sec", tok_s, it)
            print(
                f"iter={it} train_loss={loss.item():.4f} eval_loss={val_loss:.4f} tok/s={tok_s:.0f}"
            )

    ckpt_path = root / args.out
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": cfg.vocab_size,
            "block_size": cfg.block_size,
            "n_layer": cfg.n_layer,
            "n_head": cfg.n_head,
            "n_embd": cfg.n_embd,
            "dropout": cfg.dropout,
            "bias": cfg.bias,
        },
        "stoi": stoi,
        "itos": itos,
    }
    torch.save(payload, ckpt_path)
    writer.add_text("checkpoint_path", str(ckpt_path))

    ctx = args.prompt
    idx = torch.tensor([encode(ctx, stoi)], dtype=torch.long, device=device)
    out = model.generate(
        idx, max_new_tokens=args.sample_tokens, temperature=0.9, top_k=20
    )[0].tolist()
    sample = decode(out, itos)
    print()
    print(sample)
    writer.add_text("sample", sample)
    writer.close()
    print()
    print(f"saved_checkpoint={ckpt_path}")


if __name__ == "__main__":
    main()
