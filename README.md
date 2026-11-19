# GPT2-SparseAttn-MOE

A small GPT-2 style language model trained from scratch in plain PyTorch, then improved step by step with **sparse attention** and a **Mixture of Experts (MoE)**. Built to run on a free Kaggle T4 GPU.

## Experiments

Every run uses the same data, seed and hyperparameters. Only one thing changes between runs.

| Run | Model | Question |
|---|---|---|
| A | dense GPT-2 (baseline) | the score to beat |
| B | A + sliding-window sparse attention | same quality with less compute and memory? better at long context? |
| C | B + Mixture of Experts (4 experts, top-2) | lower loss at the same compute per token? |
| D | C with DeepSeek-style learned sparse attention | learned vs fixed sparsity |

Metrics: validation loss / perplexity, tokens/sec, peak GPU memory, and tokens per expert for MoE runs.

**Status:** dense model and training loop done and tested. Run A next.

## Model (run A)

- 6 layers, 6 heads, embedding size 384, context 256 tokens: **29.9M parameters**
- GPT-2 tokenizer (`tiktoken`, vocab 50257)
- RoPE positions instead of a learned position table, so the model can be tested on longer context later
- pre-LayerNorm blocks, GELU MLP, weight tying between the embedding and the output layer

## Data

[`nampdn-ai/tiny-webtext`](https://huggingface.co/datasets/nampdn-ai/tiny-webtext): only the `human` column (real web text), about **331M tokens**. 0.5% of rows are held out for validation. Tokens are stored as `uint16` in `data/train.bin` and `data/val.bin`.

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | downloads the dataset, tokenizes it, writes `train.bin` / `val.bin` |
| `config.py` | model and training settings for every run (A, B, C, D, toy) |
| `model.py` | RoPE and causal self-attention |
| `train_gpt2.py` | the full model: sliding-window attention, MLP, Block, GPT, `generate()` |
| `benchmark.py` | speed / memory of dense vs sliding attention at 256 / 1024 / 2048 |
| `train.py` | training loop: fp16 + GradScaler, gradient accumulation, warmup + cosine LR, eval, checkpoints, resume |
| `kaggle_run.ipynb` | thin Kaggle notebook: clone, find or build data, train, plot |
| `tests/` | correctness tests (RoPE, causality, attention, MLP, overfit one batch) |
| `docs/` | notes: learning log, glossary, file walkthroughs |

## Usage

```bash
pip install -r requirements.txt

# the dataset is gated: accept its terms on Hugging Face, then log in
hf auth login

python prepare_data.py                            # full dataset (~331M tokens)
python prepare_data.py --target_tokens 2000000    # small local sample

python tests/test_model.py                        # model tests
python tests/test_train.py                        # overfit one batch

python train.py --run toy                         # quick CPU test
python train.py --run A                           # real run on the GPU
python train.py --run A --resume                  # continue after a cut-off
python train_gpt2.py                              # generate text with an untrained model
```

On Kaggle, use `kaggle_run.ipynb`: the HF token comes from Kaggle Secrets (`HF_TOKEN`), the tokenized data is attached as a Kaggle Dataset (`--data_dir`), and checkpoints go to `/kaggle/working/checkpoints`.

## References

- Karpathy, [build-nanogpt](https://github.com/karpathy/build-nanogpt) / [nanoGPT](https://github.com/karpathy/nanoGPT)
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021)
- Beltagy et al., *Longformer* (2020), sliding-window attention
- Fedus et al., *Switch Transformers* (2021), MoE load balancing
- DeepSeek-AI, *DeepSeek-V3.2-Exp* (2025), DeepSeek Sparse Attention
