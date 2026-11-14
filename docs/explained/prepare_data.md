# `prepare_data.py` explained

**Goal:** turn raw web text into two flat files of token ids that training can sample from instantly.

```
tiny-webtext (parquet, streamed) ──► per doc: tiktoken ids + EOT ──► 99.5% → train.bin
                                                                  └► 0.5% → val.bin
file format: raw uint16, no header: [id0][id1][id2]...  (2 bytes each)
```

## Docstring + imports (top)
- Auth is explained here: `hf auth login` locally, the `HF_TOKEN` env variable on Kaggle. `huggingface_hub` reads `HF_TOKEN` by itself, which is why the script has no token code at all, and so there's no token to leak.
- The comment under `DATASET` records what each row holds, `human` (real web excerpt, ~145 tokens) and `bot` (Falcon-7B commentary, ~143 tokens), and the **locked decision: train on `human` only** (~331M tokens).

## `parse_args()`
| Flag | Default | Why |
|---|---|---|
| `--target_tokens` | `None` (all data) | use every row, ~331M tokens. Pass a number only for quick tests, e.g. `2000000` |
| `--val_fraction` | 0.005 | ~1.7M val tokens: a stable estimate at near-zero cost to training |
| `--batch_docs` | 1024 | docs per tokenizer call; large batches let tiktoken use all CPU threads |
| `--seed` | 1337 | same seed → same documents land in val every time |
| `--columns` | `human` | which columns become documents. Locked to `human` for all runs |

## `encode_docs(enc, texts)`
1. `encode_ordinary_batch(texts, num_threads=...)`: tokenizes the whole list in parallel and returns a list of id lists. *Ordinary* means special-token strings in the text are treated as plain text. Tested: `"Hi <|endoftext|> there"` became `1279, 91, 437, 1659, 5239, 91, 29` (`<`, `|`, `end`, `of`, `text`, `|`, `>`), not `50256`.
2. The loop flattens everything into `doc1 EOT doc2 EOT ...`.
3. `np.array(..., int64)`, then `assert max < 2**16`, then `.astype(np.uint16)`. We check *before* the cast because the cast silently wraps out-of-range values. Shape: `(n_tokens,)`.

## `main()`, setup
- `rng = np.random.default_rng(seed)`: a seeded random number generator, so the split is reproducible.
- `load_dataset(DATASET, split="train", streaming=True)`: an iterable that downloads shards lazily. **We ignore the dataset's `val` split:** its single file is byte-identical (same LFS hash) to train shard `00396`, which would be data leakage.

## `main()`, the loop
- `ds.iter(batch_size=1024)` yields dicts like `{"human": [1024 strings], "bot": [1024 strings], ...}`.
- If a requested column is missing, it raises an error listing the real columns (fail loudly instead of guessing).
- `is_val = rng.random(rows) < 0.005`: one coin flip per **row**, shape `(rows,)`. A row's human *and* bot texts go to the same side. They're near-paraphrases, so splitting them across train/val would leak.
- Each row expands into 1–2 documents (empty/`None` texts are skipped), in order human, then bot, each followed by EOT.
- `f.write(ids.tobytes())`: appends raw bytes. With streaming we don't know the final size, so we can't pre-allocate. Appending gives the same file a memmap expects.
- With `--target_tokens` set, we stop once `n_train >= target_tokens` (overshooting by at most one batch, which is harmless). Without it, we run to the end of the dataset.

## `main()`, wrap-up
- If the data ran out before the target, it prints a note.
- `meta.json` records counts, seed and vocab, so `train.py` and the write-up have exact numbers.
- Sanity check: reopen `train.bin` with `np.memmap(..., mode="r")`, assert its length equals our count, and decode the first 40 tokens. The real 2M-token run printed `'Posts Tagged ‘Trinity’.” . Tr.”. Great. . The Spirit, the Verb – Br. David Allen. How many of us…'`, and the human-only 2M test wrote 2,024,652 train tokens (× 2 bytes each) from 14,336 rows.

## How training will read it (preview of Step 5)
```python
data = np.memmap("data/train.bin", dtype=np.uint16, mode="r")   # no RAM load
i = random_start
x = data[i : i+256]        # (256,) input tokens
y = data[i+1 : i+257]      # (256,) targets, shifted by one (Step 1!)
```
