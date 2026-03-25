# minigpt-lab

用于在 MacBook Air M3（24GB 内存，MPS）上验证 PyTorch，并实现一个最小可训练的 GPT（minGPT 风格）的项目。项目根目录：`/Users/jay/Desktop/fune_tunning/model_training`

## 环境准备（uv）

```bash
cd /Users/jay/Desktop/fune_tunning/model_training
uv venv
uv pip install -r requirements.txt
```

## 你可以做什么

- 验证 PyTorch + MPS 是否可用，并跑通一次前向与损失计算
- 训练一个最小 GPT（字符级 next-token 预测）
- 用训练后的 checkpoint 进行推理生成（输入一个字符或一段提示词）
- 用 TensorBoard 看训练曲线（loss、吞吐）
- 通过单测确保核心前向逻辑没问题

## 目录结构

- `src/minigpt_lab/`：核心代码（模型与设备选择）
- `scripts/`：可直接运行的脚本（验证、训练、生成）
- `tests/`：最小单元测试
- `runs/`：TensorBoard 日志（运行后生成）
- `checkpoints/`：模型保存（运行后生成）

## 流程：验证 → 训练 → 看曲线 → 生成

### 1) 验证安装与设备

```bash
uv run python scripts/verify_env.py
```

### 2) 训练（字符级）

```bash
uv run python scripts/train_toy_gpt.py
```

训练结束会保存 `checkpoints/toy_gpt.pt`，同时把训练日志写入 `runs/`。

### 3) 看曲线（TensorBoard）

```bash
uv run tensorboard --logdir runs
```

### 4) 生成（推理）

```bash
uv run python scripts/generate_toy_gpt.py --prompt "T"
uv run python scripts/generate_toy_gpt.py --prompt "To be"
```

## 你需要关注的点

- `device=mps`：verify 输出应显示 mps=True；否则会回退到 cpu
- `eval/loss` 趋势：应整体下降；字符级任务里 loss 下降通常很快
- `temperature/top_k`：越小越稳定、越大越随机；字符级小模型容易出现“像英文但拼写不稳定”
- `block_size`：上下文长度；更大更吃显存/更慢
- `batch_size`：吞吐与显存的主要控制杆；在 M3 上内存不够时优先降它

## 核心代码导览（对应 Transformer 的哪里）

- 设备选择（M3/MPS）：`src/minigpt_lab/device.py`
- GPT 最小实现：`src/minigpt_lab/models/minigpt.py`
  - Token / Position Embedding：`wte` 与 `wpe`（输入表示层）
  - Transformer Block：`Block`（Residual + Attention + MLP）
  - Causal Self-Attention：`CausalSelfAttention`（自回归因果掩码注意力）
  - Feed-Forward / MLP：`MLP`（前馈网络）
  - LayerNorm：`LayerNorm`（预归一化）
  - LM Head：`lm_head`（输出到词表 logits）
  - 生成：`generate`（按 temperature/top-k 采样）

## 技术栈

- 训练与推理：PyTorch（包含 MPS 后端）
- 指标与可视化：TensorBoard（SummaryWriter 写 event 文件）
- 质量保障：pytest + ruff
