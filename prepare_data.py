"""
Downloads nampdn-ai/tiny-webtext, tokenizes it with the GPT-2 tokenizer and
saves data/train.bin and data/val.bin as uint16 arrays (like nanoGPT).

Usage:
  python prepare_data.py                          # full dataset (~331M tokens)
  python prepare_data.py --target_tokens 2000000  # small test
"""
import argparse
import json
import os

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

DATASET = "nampdn-ai/tiny-webtext"
# Each row has a "human" text (real web text) and a "bot" text (written by
# Falcon-7B). We only train on "human", which is about 331M tokens.


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="data")
    p.add_argument("--target_tokens", type=int, default=None)  # None = use everything
    p.add_argument("--val_fraction", type=float, default=0.005)  # 0.5% of rows for val
    p.add_argument("--batch_docs", type=int, default=1024)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--columns", default="human")
    return p.parse_args()


def encode_docs(enc, texts):
    """Tokenize a list of texts into one flat array: doc1 EOT doc2 EOT ..."""
    # encode_ordinary doesn't turn "<|endoftext|>" inside the text into the
    # special token, so the only EOTs are the ones added here
    ids_per_doc = enc.encode_ordinary_batch(texts, num_threads=os.cpu_count())
    flat = []
    for ids in ids_per_doc:
        flat.extend(ids)
        flat.append(enc.eot_token)  # 50256
    arr = np.array(flat, dtype=np.int64)
    assert arr.size == 0 or arr.max() < 2**16  # has to fit in uint16
    return arr.astype(np.uint16)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    rng = np.random.default_rng(args.seed)
    cols = args.columns.split(",")

    # only the train split: the dataset's val split is an exact copy of
    # train shard 00396, so we make our own val split instead
    ds = load_dataset(DATASET, split="train", streaming=True)

    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")
    n_train = n_val = n_docs = n_rows = 0
    bar = tqdm(total=args.target_tokens, unit="tok", unit_scale=True, desc="train tokens")

    # we don't know the total size beforehand, so just append raw bytes
    with open(train_path, "wb") as f_train, open(val_path, "wb") as f_val:
        for batch in ds.iter(batch_size=args.batch_docs):
            missing = [c for c in cols if c not in batch]
            if missing:
                raise ValueError(f"Columns {missing} not in {list(batch.keys())}")
            rows = len(batch[cols[0]])
            # split by row so the human and bot text of one row always end up
            # in the same split
            is_val = rng.random(rows) < args.val_fraction
            train_texts, val_texts = [], []
            for i in range(rows):
                docs = [batch[c][i] for c in cols if batch[c][i]]  # skip empty
                (val_texts if is_val[i] else train_texts).extend(docs)
            train_ids = encode_docs(enc, train_texts)
            val_ids = encode_docs(enc, val_texts)
            f_train.write(train_ids.tobytes())
            f_val.write(val_ids.tobytes())
            n_train += train_ids.size
            n_val += val_ids.size
            n_docs += len(train_texts) + len(val_texts)
            n_rows += rows
            bar.update(train_ids.size)
            if args.target_tokens and n_train >= args.target_tokens:
                break
    bar.close()

    if args.target_tokens and n_train < args.target_tokens:
        print(f"NOTE: dataset ran out at {n_train:,} train tokens (< target).")

    meta = {
        "dataset": DATASET, "columns": cols, "tokenizer": "gpt2",
        "vocab_size": enc.n_vocab, "eot_token": enc.eot_token, "dtype": "uint16",
        "train_tokens": n_train, "val_tokens": n_val, "rows": n_rows, "docs": n_docs,
        "val_fraction": args.val_fraction, "seed": args.seed,
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # quick check: open with memmap and decode the first few tokens
    train = np.memmap(train_path, dtype=np.uint16, mode="r")
    assert len(train) == n_train
    print(json.dumps(meta, indent=2))
    print("first 40 train tokens decoded:", repr(enc.decode(train[:40].tolist())))


if __name__ == "__main__":
    main()
