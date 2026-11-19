# `kaggle_run.ipynb` explained

A thin runner. All the real code lives in the repo; the notebook only finds files, sets paths and calls `train.py`.
Anything in `/kaggle/working` is saved as the notebook's output when a version finishes. `/kaggle/input` is read-only (attached datasets and older outputs).

---

## Cell 1: settings
```python
RUN = "A"              # a run name from config.py
PREPARE_ONLY = False   # True = only build the data
```
The only two things you change between versions. `RUN` is passed straight to `train.py --run`, so it must be a key in `config.RUNS` (A, B, C, C_k1, D).

## Cell 2: clone + install
- `git clone --depth 1`: only the latest commit, faster. The repo is public, so no token is needed.
- `%cd` (not `!cd`): `!cd` runs in a throwaway shell and changes nothing. `%cd` changes the notebook's own folder, so later `!python train.py` finds the file.
- `git log --oneline -1` prints the commit, so each result is tied to the exact code that produced it.
- Kaggle already has torch, numpy, datasets, matplotlib. Only `tiktoken` is missing.

## Cell 3: find or build the data
```python
found = glob.glob("/kaggle/input/**/train.bin", recursive=True)
```
- Searches every attached input, so it doesn't matter what you named the dataset or whether Kaggle nests it in extra folders.
- Found → `data_dir` is that folder. `np.memmap(..., mode="r")` works fine on a read-only folder.
- Not found → read `HF_TOKEN` from Kaggle Secrets into an **environment variable** (`datasets` / `huggingface_hub` look there automatically), then run `prepare_data.py --out_dir /kaggle/working/data`. The output gets saved with the version, and you turn it into a Dataset once.
- `cat meta.json` prints token counts: train should be about 331M for the full data.

## Cell 4: resume
```python
old = glob.glob(f"/kaggle/input/**/ckpt_{RUN}.pt", recursive=True)
if old and not os.path.exists(ckpt):
    shutil.copy(old[0], ckpt)
resume = "--resume" if os.path.exists(ckpt) else ""
```
- A cut-off session leaves `ckpt_A.pt` in its output. Attach that output to the next version, and this cell copies it into the writable `checkpoints/` folder.
- `train.py --resume` then restores weights, AdamW state, GradScaler state, step and data position. Same result as an uninterrupted run (we tested this locally in Step 5).
- The log file is copied too, so the loss curve continues instead of starting over.

## Cell 5: train
```python
!python -u train.py --run {RUN} --data_dir {data_dir} --out_dir {out_dir} {resume}
```
- `{...}` inside a `!` command is filled in from Python variables.
- `-u`: unbuffered, so the step lines appear live in the Kaggle log.
- What to read in the output: `tok/sec` (speed), `mem` (peak GPU memory), `validation loss` every 250 steps, and a text sample.

## Cell 6: plot
- Reads `log_A.txt` (`step train loss` / `step val loss` lines from `train.py`).
- Stores them in dicts keyed by step, so steps that appear twice after a resume just get overwritten.
- Saves `loss_A.png` to the output and prints the final val loss and perplexity = e^loss.

---

## The three versions you actually run
| Version | Accelerator | Settings | Inputs attached | Result |
|---|---|---|---|---|
| 1 | None (CPU) | `PREPARE_ONLY = True` | none | `data/` in output → New Dataset |
| 2 | GPU T4 | `PREPARE_ONLY = False`, `RUN = "A"` | the data Dataset | checkpoints + log + plot |
| 3 (only if cut off) | GPU T4 | same as 2 | data Dataset + version 2's output | resumes, finishes |

For runs B, C, D: same as version 2, only `RUN` changes. Same Dataset, so the same bytes.
