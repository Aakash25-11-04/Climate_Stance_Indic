"""Writes notebooks/use_in_colab.ipynb (run: python notebooks/make_use_in_colab.py)."""
import nbformat as nbf

REPO_GH = "https://github.com/Aakash25-11-04/Climate_Stance_Indic.git"
REPO_HF = "Aakash25-11-04/Climate_Stance_Indic"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md(f"""# Indic Climate Stance: web page, API and batch predictions in Google Colab

Labels Hindi and Bengali comments (native script, Romanized or code-mixed) as **Favour**, **Against** or **None**
toward *"Climate change and global warming is a serious concern."*

* Code: {REPO_GH.removesuffix('.git')}
* Model (v2, 11-model ensemble): https://huggingface.co/{REPO_HF}

**Before you start:** *Runtime → Change runtime type → T4 GPU* (the model has 8 transformers; CPU works but is slow).
Then run the cells from top to bottom (Shift+Enter). The first run downloads about 9 GB (the model plus the BGE-M3
encoder), which takes a few minutes.

The model is loaded **once**, by the web app started in step 2; steps 3 and 4 send their requests to that app."""),
    md("## 1. Get the code and install packages (about 2–3 minutes)\n"
       "Colab already has PyTorch, so it is not reinstalled. If Colab says *\"restart session\"*, click it and "
       "continue with step 2; the files stay."),
    code(f"""import os
if not os.path.isdir("/content/Climate_Stance_Indic"):
    !git clone -q {REPO_GH} /content/Climate_Stance_Indic
%cd /content/Climate_Stance_Indic
!git pull -q
# scikit-learn is pinned to the version the saved models were made with
!pip install -q scikit-learn==1.9.1 transformers==4.57.6 sentence-transformers==5.7.0 huggingface_hub==0.36.2 \\
    sentencepiece safetensors accelerate pyyaml tqdm indic-nlp-library indic-transliteration emoji regex \\
    rapidfuzz datasketch captum lime gradio gradio_client
!pip install -q -e . --no-deps
print("setup done")"""),
    md("""## 2. Start the public web page and API

Starts the Gradio app in the background and prints a public `https://….gradio.live` link. Anyone with the link can
use the web page (single comment or a whole CSV file) and the API, as long as this notebook keeps running
(the link is valid for about a week, but Colab stops idle sessions after a few hours).

The first start downloads and loads the model: wait until the link appears (up to about 10 minutes)."""),
    code(f"""import os, re, subprocess, time
os.chdir("/content/Climate_Stance_Indic")
# Documenting the Google Colab workflow and model execution steps
env = dict(os.environ, GRADIO_SHARE="1", STANCE_MODEL_REPO="{REPO_HF}", PYTHONUTF8="1", PYTHONUNBUFFERED="1",
           GRADIO_SERVER_PORT="7860")
log = open("/content/app.log", "w")
app_proc = subprocess.Popen(["python", "app.py"], stdout=log, stderr=subprocess.STDOUT, env=env)

PUBLIC_URL = None
for _ in range(240):                      # wait up to 20 minutes
    time.sleep(5)
    text = open("/content/app.log", encoding="utf-8", errors="ignore").read()
    m = re.search(r"https://[\\w.-]+\\.gradio\\.live", text)
    if m:
        PUBLIC_URL = m.group(0)
        break
    if app_proc.poll() is not None:
        print(text[-3000:])
        raise RuntimeError("the app stopped; see the log above")
print("Web page and API:", PUBLIC_URL)
print("Local address for this notebook: http://127.0.0.1:7860/")"""),
    md("""## 3. Final predictions for a CSV file (`Id`, `text` → `Id`, `label`)

Set your group id, run the cell and choose `input.csv`. The output keeps every `Id` exactly as in the input, in the
same order, and downloads as `output_<group_id>.csv`."""),
    code("""GROUP_ID = "your_group_id"   # <- change this

import pandas as pd
from gradio_client import Client, handle_file
from google.colab import files

client = Client("http://127.0.0.1:7860/", verbose=False)
uploaded = files.upload()
for name in uploaded:
    result_path, _ = client.predict(handle_file(name), api_name="/classify_csv")
    inp = pd.read_csv(name, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    out = pd.read_csv(result_path, dtype=str, keep_default_na=False)
    id_col = next(c for c in inp.columns if c.strip().lower() == "id")
    assert out[id_col].tolist() == inp[id_col].tolist(), "Id mismatch"
    dest = f"output_{GROUP_ID}.csv"
    out.to_csv(dest, index=False, encoding="utf-8")
    print(dest, len(out), "rows", out["label"].value_counts().to_dict())
    files.download(dest)"""),
    md("""## 4. Use the API from anywhere

Any computer can call the public link from step 2 with the `gradio_client` package (`pip install gradio_client`).
Two endpoints exist: `/classify` (one comment) and `/classify_csv` (a CSV file with `Id` and `text`)."""),
    code("""from gradio_client import Client, handle_file

api = Client(PUBLIC_URL, verbose=False)        # or paste the https://….gradio.live link
label, _, info = api.predict("ग्लोबल वार्मिंग सब झूठ है भाई", "auto", "None", api_name="/classify")
print(label["label"], [(c["label"], round(c["confidence"], 3)) for c in label["confidences"]])"""),
    md("Stop the web app when you are done (or just close the notebook):"),
    code("""app_proc.terminate()"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU", "colab": {"provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}})
nbf.write(nb, "notebooks/use_in_colab.ipynb")
print("wrote notebooks/use_in_colab.ipynb")
