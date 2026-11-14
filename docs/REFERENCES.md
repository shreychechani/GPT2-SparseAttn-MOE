# References

Grouped by project step. ⭐ = start here. All links checked on 2026-11-12.
Use these to **understand** and to **cite** in the presentation. Don't copy-paste code: each one differs from our design in ways noted below, and the point of the project is building it ourselves.

## GPT-2 from scratch (Steps 2–7)
- ⭐ **karpathy/nanoGPT**: https://github.com/karpathy/nanoGPT
  The closest match to our project. Our `.bin` uint16 data format and the overall `model.py`/`train.py` split come from here.
  *Differs:* learned position embeddings (we use RoPE), no sparse attention or MoE, uses `torch.compile` and bf16 (T4 can't do bf16).
- ⭐ **Karpathy, "Let's reproduce GPT-2 (124M)"** (code + YouTube video): https://github.com/karpathy/build-nanogpt
  4-hour video building GPT-2 line by line: weight tying, init, AdamW, LR schedule, gradient accumulation. Excellent for Steps 4–5.
- **Jay Alammar, "The Illustrated GPT-2"**: https://jalammar.github.io/illustrated-gpt2/
  Pictures of what attention and the MLP do. Good for presentation diagrams.
- **"The Annotated Transformer" (Harvard NLP)**: https://nlp.seas.harvard.edu/annotated-transformer/
  The original 2017 Transformer paper, with code interleaved.

## RoPE (Step 4a)
- ⭐ **EleutherAI blog, "Rotary Embeddings: A Relative Revolution"**: https://blog.eleuther.ai/rotary-embeddings/
  Readable explanation plus code. *Differs:* pairs `i` with `i+d/2`. We pair neighbours `(0,1),(2,3)…`, which is equivalent up to reordering.
- **Paper, RoFormer (Su et al., 2021)**: https://arxiv.org/abs/2104.09864. Cite this one.

## Sparse attention (Step 8)
- ⭐ **lucidrains/local-attention**: https://github.com/lucidrains/local-attention
  Sliding-window attention in PyTorch done with **reshapes into windows**: the same "actually skip compute" idea as our block-sparse version. Read it to see the reshape trick, then write ours.
- **Paper, Sparse Transformers (Child et al., OpenAI, 2019)**: https://arxiv.org/abs/1904.10509. The original "fixed sparsity patterns" paper.
- **Paper, Longformer (Beltagy et al., 2020)**: https://arxiv.org/abs/2004.05150 · code: https://github.com/allenai/longformer
  Sliding window + **global tokens**: exactly our `n_global` option.
- **Paper, BigBird (Zaheer et al., 2020)**: https://arxiv.org/abs/2007.14062 · code: https://github.com/google-research/bigbird
  **Block**-sparse: window + global + random blocks. Its "blockified" implementation is the closest to ours.
- **Paper, Mistral 7B (2023)**: https://arxiv.org/abs/2310.06825. A modern production model using sliding-window attention. Good for "this is used in real models" in the presentation.
- **PyTorch blog, FlexAttention**: https://pytorch.org/blog/flexattention/. How sliding windows are done with block masks in modern PyTorch. *Differs:* a library feature that needs `torch.compile`; we build it by hand.

## Mixture of Experts (Step 10)
- ⭐ **makeMoE, "Implement a Sparse MoE LM from scratch"** (HF blog + repo): https://huggingface.co/blog/AviSoori1x/makemoe-from-scratch · https://github.com/AviSoori1x/makeMoE
  A top-k router + experts added to a Karpathy-style GPT. The closest "GPT + MoE from scratch" tutorial.
  *Differs:* character-level and tiny, uses noisy top-k gating and no Switch load-balancing loss (we add that).
- ⭐ **Hugging Face, "Mixture of Experts Explained"**: https://huggingface.co/blog/moe. Concepts: routing, load balancing, capacity, history.
- **Maarten Grootendorst, "A Visual Guide to Mixture of Experts"**: https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts. Very visual, great for slides.
- **Paper, Switch Transformer (Fedus et al., 2021)**: https://arxiv.org/abs/2101.03961. **Our load-balancing loss comes from here** (Section 2.2), plus top-1 routing.
- **Paper, Outrageously Large Neural Networks (Shazeer et al., 2017)**: https://arxiv.org/abs/1701.06538. The original sparse MoE layer.
- **Paper, Mixtral of Experts (2024)**: https://arxiv.org/abs/2401.04088. A modern top-2 MoE (8 experts). Good real-world comparison for our top-2.

## DeepSeek Sparse Attention (Step 12)
- ⭐ **deepseek-ai/DeepSeek-V3.2-Exp** (tech report PDF + inference code with the lightning indexer): https://github.com/deepseek-ai/DeepSeek-V3.2-Exp
  *Differs:* huge model, FP8 kernels. We'll re-implement only the idea (a small indexer scores tokens → top-k → attention on the selected ones).
- **Paper, Native Sparse Attention (DeepSeek, 2025)**: https://arxiv.org/abs/2502.11089. DeepSeek's earlier learned-sparsity design. Useful background on why learned beats fixed patterns.

## Honest note
No single repo combines GPT-2 + block-sparse attention + MoE + DSA the way this project does. That combination, and the fair A/B/C/D comparison, is what makes the project yours.
