"""Writes notebooks/use_in_colab.ipynb (run: python notebooks/make_use_in_colab.py)."""
import nbformat as nbf

REPO_GH = "https://github.com/Aakash25-11-04/Climate_Stance_Indic.git"
REPO_HF = "Aakash25-11-04/Climate_Stance_Indic"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md(f"""# Indic Climate Stance: predictions for input.csv in Google Colab

Labels Hindi and Bengali comments (native script, Romanized or code-mixed) as **Favour**, **Against** or **None**
toward *"Climate change and global warming is a serious concern."*

* Code: {REPO_GH.removesuffix('.git')}
* Model (v2, 11-model ensemble): https://huggingface.co/{REPO_HF}

**Before you start:** *Runtime → Change runtime type → T4 GPU* (CPU works but is slow).
Run the three steps from top to bottom (Shift+Enter)."""),
    md("## 1. Get the code and install packages (about 2–3 minutes)\n"
       "If Colab says *\"restart session\"*, click it and continue with step 2; the files stay."),
    code(f"""import os
if not os.path.isdir("/content/Climate_Stance_Indic"):
    !git clone -q {REPO_GH} /content/Climate_Stance_Indic
%cd /content/Climate_Stance_Indic
!git pull -q
# scikit-learn is pinned to the version the saved models were made with
!pip install -q scikit-learn==1.9.1 transformers==4.57.6 sentence-transformers==5.7.0 huggingface_hub==0.36.2 \\
    sentencepiece safetensors accelerate pyyaml tqdm indic-nlp-library indic-transliteration emoji regex openpyxl xlrd
!pip install -q -e . --no-deps
print("setup done")"""),
    md("## 2. Load the model from Hugging Face\n"
       "The first run downloads about 9 GB (the model plus the BGE-M3 encoder): about 10 minutes."),
    code(f"""import os, sys
os.chdir("/content/Climate_Stance_Indic")
os.environ["PYTHONUTF8"] = "1"
for p in ("scripts", "src"):
    if p not in sys.path:
        sys.path.insert(0, p)
        # Documenting the Google Colab workflow and model execution steps

import numpy as np
import pandas as pd
from predict import FinalModel, guess_language
from stance.utils import LABELS, read_input_table

model = FinalModel("final", hub="{REPO_HF}")
print("model ready:", model.spec.get("version", ""), model.spec.get("candidate", model.spec["type"]))"""),
    md("""## 3. Upload the input file and download `output_7.csv`

The input can be a CSV or an Excel file (`.csv`, `.xlsx`, `.xls`) with an `id` column and a `text` or `comments`
column. The output has the columns `id` (named as in the input) and `label`, with every id exactly as in the input
and in the same order."""),
    code("""GROUP_ID = "7"
from google.colab import files

uploaded = files.upload()   # choose the input file (.csv / .xlsx / .xls), not the notebook
names = [n for n in uploaded if n.lower().endswith((".csv", ".xlsx", ".xls"))]
if not names:
    raise SystemExit(f"Please choose a .csv or Excel file (you chose {list(uploaded)}). Run this cell again.")
name = names[0]
try:   # every cell read as text: IDs stay exactly as written ("007" stays "007")
    df, id_col, text_col = read_input_table(name)
except ValueError as e:
    raise SystemExit(str(e))
print(f"read {name}: {len(df)} rows, id column '{id_col}', text column '{text_col}'")

texts = [t if t.strip() else "." for t in df[text_col]]
langs = [guess_language(t) for t in texts]
labels = []
for b in range(0, len(texts), 32):
    probs = model.predict_proba(texts[b:b + 32], langs[b:b + 32])
    labels += [LABELS[i] for i in np.asarray(probs).argmax(1)]

out = pd.DataFrame({id_col: df[id_col].values, "label": labels})
assert out[id_col].tolist() == df[id_col].tolist() and len(out) == len(df), "Id mismatch"
dest = f"output_{GROUP_ID}.csv"
out.to_csv(dest, index=False, encoding="utf-8")
print(dest, len(out), "rows", out["label"].value_counts().to_dict())
print("saved in Colab at", os.path.abspath(dest))

# Download: (1) browser download started automatically, (2) Colab's own download, (3) a button to click
import base64
from IPython.display import HTML, display
b64 = base64.b64encode(open(dest, "rb").read()).decode()
display(HTML(f'''
<a id="dl_{GROUP_ID}" download="{dest}" href="data:text/csv;base64,{b64}"
   style="display:inline-block;padding:10px 18px;background:#1a73e8;color:#fff;border-radius:6px;
          font-weight:bold;text-decoration:none;margin-top:8px">Download {dest}</a>
<script>document.getElementById("dl_{GROUP_ID}").click();</script>'''))
try:
    files.download(dest)
except Exception as e:
    print("Colab download not available here:", e)
print("If no file appeared in your Downloads folder, click the blue button above.")

SAVE_TO_DRIVE = False   # set to True to also save a copy in your Google Drive (asks for permission once)
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    import shutil
    shutil.copy(dest, f"/content/drive/MyDrive/{dest}")
    print("also saved to Google Drive: MyDrive/" + dest)"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}})
nbf.write(nb, "notebooks/use_in_colab.ipynb")
print("wrote notebooks/use_in_colab.ipynb")
