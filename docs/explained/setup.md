# Setup files explained

## `requirements.txt`
One dependency per line, `name>=minimum_version`. `pip install -r requirements.txt` reads it top to bottom.
- `>=` and not `==`: we want "at least this new" so it works both locally and on Kaggle, where torch comes preinstalled with CUDA support.
- `torch>=2.4`: the floor that guarantees the modern `torch.amp` API (autocast/GradScaler).
- The comment after each line says *why* we need the package, so a reader never has to guess.

## `.gitignore`
Each line is a pattern. A trailing `/` means "this folder".
| Pattern | Why it's ignored |
|---|---|
| `.venv/`, `__pycache__/`, `*.pyc` | Machine-specific and rebuildable. A venv holds absolute paths, so it breaks on another computer. |
| `.env` | Holds secrets (HF token). Once pushed to GitHub, consider it leaked forever, even if deleted later. |
| `data/`, `*.bin` | The tokenized dataset (~1.2 GB). GitHub rejects files over 100 MB, and `prepare_data.py` can rebuild it. |
| `checkpoints/`, `out/`, `*.pt` | Model weights, hundreds of MB each. They live in `/kaggle/working`. |
| `.DS_Store`, `.vscode/`, `.ipynb_checkpoints/` | OS/editor clutter. |

How we tested it: we created fake `data/fake_test.bin` and `.env` files, ran `git status`, and confirmed git didn't list them.

## Commands used
```bash
python3 -m venv .venv                 # create the env
source .venv/bin/activate             # use it in this terminal (prompt shows "(.venv)")
pip install -r requirements.txt       # install deps into .venv only
git init -b main                      # new repo, default branch "main"
```
