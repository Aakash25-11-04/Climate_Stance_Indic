# Running the project on another computer

The code is on GitHub and the trained model is on Hugging Face, so a new computer needs nothing
from this laptop.

- Code: https://github.com/Aakash25-11-04/Climate_Stance_Indic
- Model: https://huggingface.co/Aakash25-11-04/Climate_Stance_Indic (public: no login needed)

**The same three steps as the Colab notebook:** (1) install, (2) load the model from Hugging Face,
(3) turn `input.csv` into `output_7.csv`. On a laptop, steps 2 and 3 are one command (Step 4 below).

## What the computer needs

| | Minimum | Notes |
|---|---|---|
| OS | Windows 10/11, Linux or macOS | commands below are for Windows PowerShell; Linux/macOS differences are noted |
| RAM | 16 GB | the final model is 11 models (8 transformers) |
| Disk | about 20 GB free | Python packages + about 8 GB model + 2.3 GB BGE-M3 encoder |
| GPU | **not required** | CPU works but is slow (roughly 10–20 minutes for 1,000 comments); an NVIDIA GPU takes a few minutes |
| Internet | yes, for the first run | downloads about 10 GB once, then everything is cached |

## Step 1. Install Python and Git (once)

- **Python 3.11**: https://www.python.org/downloads/ (tick **"Add Python to PATH"** during setup)
- **Git**: https://git-scm.com/downloads

Check in a new terminal:

```powershell
python --version    # Python 3.11.x
git --version
```

## Step 2. Download the code

```powershell
cd $HOME\Desktop
git clone https://github.com/Aakash25-11-04/Climate_Stance_Indic.git
cd Climate_Stance_Indic
```

## Step 3. Create a virtual environment and install packages

```powershell
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
```

Install PyTorch. Pick **one** line:

```powershell
# NVIDIA GPU (CUDA 12.6):
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
# No NVIDIA GPU (CPU only, also for macOS):
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
```

Then the rest of the project:

```powershell
pip install -r requirements.txt
pip install scikit-learn==1.9.1     # the version the saved models were made with
pip install -e .
```

This takes 5–15 minutes. If PowerShell refuses to run `activate` ("running scripts is disabled"), run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

## Step 4. Final predictions: `input.csv` -> `output_7.csv`

`input.csv` has the columns `Id,text`. This writes `output_7.csv` with the columns `Id,label`, every `Id`
exactly as in the input and in the same order:

```powershell
$env:PYTHONUTF8 = "1"
python scripts/predict.py --input input.csv --output output_7.csv --submission --hub Aakash25-11-04/Climate_Stance_Indic
```

The first run downloads the model (about 10 GB with the encoder). The "tokenizer ... incorrect regex pattern"
warnings are harmless. At the end it prints the number of rows and the count of each label.

## Step 4b. Label comments with probabilities

Put your comments in a CSV file with columns `id,text` (like `test_text_only.csv`), then:

```powershell
$env:PYTHONUTF8 = "1"
python scripts/predict.py --input my_comments.csv --output my_results.csv --hub Aakash25-11-04/Climate_Stance_Indic
```

- Output columns: `id, label, p_Favour, p_Against, p_None`.
- Optional: add a `language` column (`hi` or `bn`). Without it, the language is guessed from the script and words.
- Force CPU with `--device cpu`.

## Step 5 (optional). The demo web app

```powershell
$env:PYTHONUTF8 = "1"
$env:STANCE_MODEL_REPO = "Aakash25-11-04/Climate_Stance_Indic"
python app.py
```

Open http://127.0.0.1:7860 in a browser, type a Hindi or Bengali comment, and see the stance with the
words that influenced it.

## Use it from your own Python code

```python
from huggingface_hub import snapshot_download
from stance.models.ensemble import EnsembleModel

model = EnsembleModel.from_dir(snapshot_download("Aakash25-11-04/Climate_Stance_Indic"))
probs = model.predict_proba(["जलवायु परिवर्तन एक गंभीर समस्या है"], ["hi"])  # columns: Favour, Against, None
```

## Google Colab (no installation on your computer)

Open the ready-made notebook in Colab and run the cells top to bottom:

https://colab.research.google.com/github/Aakash25-11-04/Climate_Stance_Indic/blob/main/notebooks/use_in_colab.ipynb

It clones this repo, installs the packages, loads the model from Hugging Face, labels example comments or an
uploaded CSV, and can start the web demo with a public link. No login is needed: the model is public.

## Retraining everything from scratch (optional, needs an NVIDIA GPU)

```powershell
.\run_all.ps1           # full pipeline: about a day on a 4 GB GPU
.\run_all.ps1 -Quick    # 10–20 minute smoke test on tiny subsets
```

## Common problems

| Problem | Fix |
|---|---|
| `python` not found | reinstall Python with "Add Python to PATH", then open a new terminal |
| `401` / "Repository not found" when downloading | check the repo name is exactly `Aakash25-11-04/Climate_Stance_Indic`; if the model was made private again, run `hf auth login` |
| Garbled Hindi/Bengali text or `UnicodeEncodeError` | run `$env:PYTHONUTF8 = "1"` first |
| `CUDA out of memory` | add `--device cpu` |
| Very slow first run | it is downloading about 4 GB once; later runs are fast |
