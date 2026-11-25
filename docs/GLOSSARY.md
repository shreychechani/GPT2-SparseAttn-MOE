# Glossary

Alphabetical. One or two plain sentences per term.

**.gitignore**: a file listing paths git should pretend don't exist, such as secrets, big data and generated files, so they never get committed.

**Activation function (nonlinearity)**: a simple non-straight function (GELU, ReLU) applied after a Linear layer. Without one, any stack of Linear layers collapses into a single Linear layer, so depth would add nothing.

**Active parameters**: the parameters actually used to process one token. In a dense model, all of them. In an MoE model, fewer than the total, because each token visits only `top_k` experts.

**AdamW**: the optimizer we use. Like Adam, it keeps a running average of each parameter's gradient (momentum) and squared gradient (to scale the step), and applies weight decay separately ("decoupled").

**Attention (self-attention)**: each token builds a weighted mix of the other tokens' information, where the weights say how relevant each other token is. "Self" because the tokens attend to their own sequence.

**Auxiliary loss (aux loss)**: an extra term added to the main training loss to push the model toward some behaviour. For MoE: `loss = CE + 0.01 * load_balancing_loss`. Only used while training, so validation loss stays plain cross-entropy.

**Autocast (mixed precision)**: `torch.autocast` runs the heavy matmuls in fp16 but keeps sensitive operations (softmax, loss, weight updates) in fp32. Speed of fp16, safety of fp32.

**Autoregressive**: generating one token at a time, where each new token is fed back in as input for the next prediction.

**Batch**: a group of training examples processed together. For us, B = 32 sequences of T = 256 tokens, as tensors `x` and `y` of shape `(32, 256)`.

**Bias (in a layer)**: a learned number added after a multiplication (`y = Wx + b`), letting the layer shift its output. GPT-2 uses biases. Many newer models drop them.

**Block (3 meanings in this project)**: (1) *Transformer block*: one layer of the model, `Block` in `train_gpt2.py` = LayerNorm, attention, LayerNorm, MLP/MoE, with residual adds. We stack 6. (2) *Attention block*: a chunk of 64 consecutive tokens in the sliding window (`attn_block`). (3) `block_size`: the context length, 256. Same word, unrelated things.

**Block-sparse attention**: sparse attention done on whole blocks of tokens (64 for us): cut the sequence into blocks and give each query block only a few key blocks. Skipped blocks are never computed, which is why it really saves work, unlike masking.

**BPE (Byte-Pair Encoding)**: a tokenizer that starts from bytes and repeatedly merges the most frequent adjacent pair into a new token. Common words become one token, rare words become several pieces. `"Shrey"` → `'Sh','rey'`.

**Capacity factor**: in big MoE systems (Switch, GShard), a hard limit on how many tokens one expert may take per batch, so every expert gets a fixed-size tensor. Extra tokens are dropped. We don't use it: on one GPU we can just gather whatever tokens picked each expert.

**Causal (masking)**: the rule that the prediction at position t may only use tokens at positions ≤ t. Otherwise the model could cheat by looking at the answer.

**Checkpoint**: a saved snapshot of training (weights, optimizer state, step, data position) so training can continue after a crash or a Kaggle session cut-off.

**Chinchilla rule of thumb**: a compute-efficient model should see about 20 training tokens per parameter. It was derived on big models, where embeddings are a small share of the parameters. For tiny models like ours (~19.3M of ~30M params are embeddings) it is a loose guide at best.

**Context length (block size)**: the maximum number of tokens the model sees at once (256 for our baseline).

**Cross-entropy loss**: −ln(probability the model gave to the correct next token), averaged over positions. 0 means perfectly confident and correct; higher means more surprised. p=0.5 → 0.693.

**CUDA**: NVIDIA's system for running general computations on its GPUs. PyTorch uses it on Kaggle's T4 (`device="cuda"`).

**d_model (n_embd)**: the length of the vector that represents each token inside the model. 384 for us.

**Data leakage**: when evaluation data also appears in training data, so the score looks better than the model really is. Example: tiny-webtext's `val` split is a copy of one train shard.

**Dataclass**: a Python class that is mainly a bundle of named, typed fields, written with `@dataclass`. `frozen=True` makes it read-only.

**Dead neuron**: a ReLU unit whose input is negative for every example, so its output and gradient are always 0 and it can never learn again. GELU's smooth negative side avoids this.

**Dependency**: a library your code needs in order to run, e.g. `torch`. Listed in `requirements.txt`.

**Dot product**: multiply two vectors element by element and add up the results. A big positive value means they point in similar directions. Attention uses it to score how relevant one token is to another.

**Dropout**: randomly zeroing some activations during training so the model can't rely on any single one. A defence against overfitting. Off (0.0) for us.

**Embedding**: a learned lookup table that turns an integer id into a vector. Token id 464 → row 464 of a `(50257, 384)` matrix.

**Environment variable**: a named value the operating system hands to every program it starts, e.g. `HF_TOKEN`. Set it once in the notebook with `os.environ[...]` and child processes like `!python prepare_data.py` can read it, without the secret ever appearing in code.

**EOT (end-of-text) token**: a special token (id 50256 in GPT-2) placed between documents, so the model learns where one text ends and another begins.

**Epoch**: one full pass over the training data. For us, ~1.25M chunks of 256 tokens ≈ 4,865 optimizer steps.

**Expert**: in MoE, one of several separate MLPs in the same layer. Ours are normal `MLP` blocks. Each token only goes through the few experts the router picks.

**FLOPs**: floating-point operations, a count of how much math something does. Attention costs about `T x keys_per_query x hd` multiply-adds per head, so fewer keys per query = fewer FLOPs.

**fp16 (half precision)**: 16-bit floating-point numbers: half the memory and much faster on a T4 than 32-bit, but they can't represent very small values (below ~6e-8 they round to 0).

**Gate weight**: the number an expert's output gets multiplied by before the outputs are added. For top-2 it's the two router probabilities rescaled to sum to 1, e.g. 0.6 and 0.4.

**Gated dataset**: a Hugging Face dataset you can only download after accepting its terms on the website and authenticating with a token.

**GELU**: the activation GPT-2 uses: roughly `x × (probability x is above a random normal value)`. Smooth near 0 and lets small negatives through. `GELU(-1) = -0.16`, `GELU(0.5) = 0.35`, `GELU(3) = 3.0`.

**Global tokens**: a few tokens (here, the first `n_global` of the sequence) that every query may attend to, even when they are outside its window. A cheap way to give every position a route to far-away information. Off (0) for run B.

**GPU**: a chip with thousands of small cores that do many multiplications at once. Neural networks are mostly big matrix multiplications, so GPUs make training them much faster.

**Gradient**: for each parameter, the direction and amount the loss would change if you nudged that parameter. Training moves each parameter a little against its gradient, downhill on the loss.

**Gradient accumulation**: running several small batches and adding up their gradients before one optimizer step, to get a big effective batch without the memory of a big batch.

**Gradient clipping**: if the total size (norm) of all gradients is above a limit (1.0 for us), scale them all down to that limit. Stops one bad batch from wrecking the weights.

**GradScaler**: multiplies the loss by a large factor before `backward()` so tiny fp16 gradients don't underflow to 0, then divides them back before the optimizer step. Skips a step if any gradient is inf/NaN.

**HF token**: a secret key from huggingface.co/settings/tokens that proves who you are. Never put it in code. Read it from the `HF_TOKEN` env variable or Kaggle Secrets.

**Hyperparameter**: a setting *we* choose before training (learning rate, layers, batch size), as opposed to a parameter the model learns.

**Kaggle Dataset**: a versioned folder of files you upload or create on Kaggle, which any notebook can attach read-only under `/kaggle/input/`. We store `train.bin` / `val.bin` there once, so every run uses the exact same bytes.

**Kaggle Secrets**: Kaggle's place for private values like tokens (Add-ons -> Secrets). The notebook reads them with `UserSecretsClient().get_secret("HF_TOKEN")`, so they never show up in the notebook or on GitHub.

**Language model**: a model that, given a sequence of tokens, outputs a probability for every possible next token.

**LayerNorm**: rescales each token's vector to mean 0 and variance 1, then applies a learned scale and shift. Keeps the numbers in a healthy range as they pass through many layers.

**Learning rate (LR)**: how big a step the optimizer takes when updating weights. Too high and training explodes; too low and it crawls.

**Load-balancing loss (Switch)**: `E * sum_e(f_e * P_e)`, where `f_e` = share of tokens sent to expert e and `P_e` = average router probability for e. It is 1.0 when all experts get an equal share and grows when a few experts take everything (2.0 when 2 of 4 take it all). Example: loads `[0.25, 0.25, 0.25, 0.25]` give 1.0.

**Logits**: the raw, unnormalized scores the model outputs, one per vocabulary token. They can be any real number. Softmax turns them into probabilities.

**Memmap (memory-mapped file)**: a file on disk that you index like an array. The OS loads only the parts you actually read. `np.memmap('train.bin', dtype=np.uint16, mode='r')[1000:1256]` reads just 512 bytes.

**Mixture of Experts (MoE)**: replace one MLP with several "expert" MLPs plus a router that sends each token to only a few of them. More total parameters, similar compute per token.

**MLP (feed-forward network)**: the part of each transformer block that processes every token on its own: expand d → 4d, apply a nonlinearity, shrink 4d → d.

**Momentum**: a running average of recent gradients (beta1 = 0.9). It smooths out noisy steps, like a ball rolling downhill that doesn't stop at every bump.

**MPS (Metal Performance Shaders)**: Apple's GPU backend for PyTorch on M-series Macs (`device="mps"`). Useful locally, but it isn't CUDA, so CUDA-only features like `GradScaler` behave differently or don't apply.

**Multi-head attention**: running several smaller attentions (6 heads × 64 dims) in parallel instead of one big one, so different heads can track different relationships (e.g. previous word vs. subject of the sentence).

**Next-token prediction**: the training task. Given tokens 0..t, predict token t+1. Inputs `x = tokens[0:T]`, targets `y = tokens[1:T+1]`.

**Notebook output (Kaggle)**: everything in `/kaggle/working` when a saved version finishes. It is kept, can be downloaded, turned into a Dataset, or attached as input to a later version (that's how we resume from a checkpoint).

**Optimizer**: the algorithm that turns gradients into weight updates (SGD, Adam, AdamW). `opt.step()` applies one update.

**Overfitting**: when a model memorizes its training data instead of learning general patterns. Training loss keeps falling while validation loss rises.

**Packing**: concatenating documents end to end (separated by EOT) instead of padding each to a fixed length, so no compute is wasted on padding.

**Padding**: filler tokens added to make short sequences a fixed length. Wasted compute, which is why we use packing instead.

**Parameter**: a number inside the model that training adjusts (a weight or bias). Run A has 30,044,544.

**Parquet**: a compressed, column-based file format for tables. Hugging Face stores tiny-webtext as parquet shards.

**Perplexity**: e^loss. Roughly "how many tokens the model is effectively choosing between". Loss 2.303 → perplexity 10.

**Pinned memory**: CPU memory that the operating system won't move around, so the GPU can copy from it directly and faster. `x.pin_memory().to('cuda', non_blocking=True)`.

**Position embedding (learned)**: GPT-2's way of encoding order: a lookup table with one learned vector per position, added to the token vector. It can't handle positions beyond the table's size.

**PyTorch**: a Python library for tensors that can run on a GPU, with automatic gradients (autograd) and ready-made neural-network layers.

**Query, key, value (q, k, v)**: three vectors each token makes from its embedding. Query = "what am I looking for?", key = "what do I contain?", value = "what will I hand over if picked?". Score = query·key; output = score-weighted sum of values.

**Random seed / generator**: a starting number that makes 'random' choices repeatable. We give the data shuffle its own `torch.Generator` (seed 1337), so model init can't change which batches a run sees.

**Reference implementation**: a slow but obviously-correct version of something, used only to check the fast version gives the same numbers. Our masked T x T attention is one.

**ReLU**: `max(0, x)`: keep positives, zero out negatives. Simple and fast, but it has a hard corner at 0 and can produce dead neurons.

**Router collapse**: an MoE failure where the router sends almost every token to one or two experts. Those experts get trained more, so they get even better, so they get picked even more. The rest stop learning. The load-balancing loss prevents it.

**RoPE (rotary position embedding)**: encodes position by rotating each query/key vector (as 2D pairs) by an angle proportional to its position. Dot products then depend only on the distance between tokens. 0 parameters. Used by LLaMA and DeepSeek.

**Router (gate)**: a small Linear layer (384 -> 4, no bias) that gives each token one score per expert. Softmax turns the scores into probabilities, and the top-k experts are used. It learns along with the rest of the model.

**Save & Run All (Kaggle commit)**: runs the whole notebook top to bottom in the background as a saved version, so you can close the browser. Limited to 12 hours per session on GPU.

**Scaled dot-product**: dividing q·k by √head_dim. Without it, scores grow with head size (std 8 for hd=64), softmax becomes almost one-hot, and gradients vanish.

**SDPA (`F.scaled_dot_product_attention`)**: PyTorch's built-in fused attention. Same math as the hand-written version, but it never stores the full T×T score matrix, so it's faster and uses far less memory.

**Shard**: one file out of a dataset that is split into many files (tiny-webtext train = 69 parquet shards).

**Sliding-window attention**: each token attends only to the tokens close behind it, not the whole past. Ours: the token's own block of 64 plus the previous block, so 65 to 128 keys. Cost grows like T x window instead of T x T.

**Smoke test**: a quick, cheap test that the whole thing runs and basically works (loss drops, a single batch can be memorized) before spending real time or GPU on it.

**Softmax**: turns a list of scores into probabilities: exponentiate each, then divide by the sum. `[2.0, 1.0, 0.1, -1.0]` → `[0.638, 0.235, 0.095, 0.032]`.

**Streaming (datasets)**: reading a dataset row by row as it downloads, instead of downloading and converting all of it first.

**SwiGLU**: a gated MLP used by LLaMA and DeepSeek: `(Swish(xW1) * xW3) W2`. Slightly better than GELU, but needs 3 weight matrices instead of 2. We stay with GELU to match GPT-2.

**Synthetic data**: training text generated by another AI model instead of written by people. Usually fluent and clean, but more repetitive and less varied. Half of our data (the `bot` column) is synthetic.

**Tensor**: an n-dimensional array of numbers (like a numpy array) that can live on a GPU and remember how it was computed, so gradients can flow back through it. Example: a batch of 4 sequences of 256 token ids is a tensor of shape `(4, 256)`.

**Tokenizer**: converts text into a list of integer ids and back. `"Hello world"` → `[15496, 995]` with GPT-2's tokenizer.

**Top-k routing**: send each token only to the k experts with the highest router probability (k=2 or k=1 for us). The other experts are skipped for that token, which is where MoE saves compute.

**Train/validation split**: dividing data into a part the model learns from and a held-out part used only to measure it.

**uint16**: unsigned 16-bit integer, values 0–65535, 2 bytes each. Enough for GPT-2 ids (max 50256), and 4× smaller than int64.

**Unbuffered output (`python -u`)**: Python normally collects printed text and writes it in chunks when its output goes to a pipe instead of a screen. `-u` makes every print show up immediately, so the Kaggle log is live.

**Underflow**: when a number is too small for its format and becomes exactly 0. In fp16 this kills small gradients, which is why we use GradScaler.

**Validation loss**: loss on held-out text the model never trains on. It measures real generalization, not memorization.

**Virtual environment (venv)**: a private folder holding its own Python and installed packages for one project, so projects don't break each other's package versions.

**Vocabulary (vocab)**: the full set of tokens a tokenizer knows. GPT-2 has 50257.

**Warmup + cosine decay**: an LR schedule. Ramp the LR up from 0 over the first steps (warmup), then lower it smoothly along a cosine curve to a minimum.

**Weight decay**: shrinking weights slightly toward 0 every step (`w -= lr * wd * w`, wd = 0.1), which keeps them from growing huge. Applied only to 2D weight matrices, not to biases or LayerNorm.

**Weight tying**: using the same matrix for the input token embedding and the output layer that produces logits. Saves V·d = 19.3M parameters for us and usually helps small models.
