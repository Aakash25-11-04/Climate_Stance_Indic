#!/usr/bin/env python
"""Assemble a ready-to-push Hugging Face Space folder in space/ (does NOT upload anything).

    python scripts/prepare_space.py --model_repo <your-user>/indic-climate-stance

space/ contains app.py, the stance package (src/stance), scripts/predict.py (language guessing),
requirements.txt (from requirements-space.txt) and a README.md with the Space metadata header.
The Space downloads the transformer weights from the model repo at start-up
(environment variable STANCE_MODEL_REPO, written into the README header and app defaults).

--docker builds a Docker Space instead (sdk: docker, app_port 7860): a Dockerfile with a non-root user (UID 1000),
CPU-only PyTorch, HF_HOME on a writable path, and the Gradio app listening on ${PORT:-7860}.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_repo", required=True)
    ap.add_argument("--out", default="space")
    ap.add_argument("--docker", action="store_true", help="Docker Space instead of a Gradio-SDK Space")
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists():
        shutil.rmtree(out)
    (out / "scripts").mkdir(parents=True)
    shutil.copytree(ROOT / "src" / "stance", out / "src" / "stance", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "scripts" / "predict.py", out / "scripts" / "predict.py")
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    app = app.replace('repo = os.environ.get("STANCE_MODEL_REPO")', f'repo = os.environ.get("STANCE_MODEL_REPO", "{args.model_repo}")')
    app = app.replace('os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")', 'os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0")')
    (out / "app.py").write_text(app, encoding="utf-8")
    # Gradio comes from the Space SDK (sdk_version below); scikit-learn is pinned to the version that pickled the models.
    import gradio
    import sklearn

    skip = ("gradio", "scikit-learn") + (("torch",) if args.docker else ())  # Docker installs CPU torch itself
    reqs = [l for l in (ROOT / "requirements-space.txt").read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith(skip)]
    reqs.append(f"scikit-learn=={sklearn.__version__}")
    if args.docker:
        reqs.append(f"gradio=={gradio.__version__}")
    (out / "requirements.txt").write_text("".join(r + "\n" for r in reqs), encoding="utf-8")
    if args.docker:
        write_docker(out, args.model_repo)
        print(f"-> {out}  (Docker Space: git push it to https://huggingface.co/spaces/<user>/<space>)")
        return
    (out / "README.md").write_text(f"""---
title: Indic Climate Stance
emoji: 🌍
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: {gradio.__version__}
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
---

Stance of Hindi / Bengali comments toward "Climate change and global warming is a serious concern".
Model: https://huggingface.co/{args.model_repo}
""", encoding="utf-8")
    print(f"-> {out}  (push it as a Gradio Space, see MANUAL_TASKS.md step 7)")


DOCKERFILE = """FROM python:3.11-slim

# Hugging Face Spaces run the container as a non-root user with UID 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \\
    PATH=/home/user/.local/bin:$PATH \\
    HF_HOME=/home/user/app/.cache/huggingface \\
    PYTHONUTF8=1 \\
    PYTHONUNBUFFERED=1 \\
    GRADIO_SERVER_NAME=0.0.0.0 \\
    STANCE_MODEL_REPO=@MODEL_REPO@
WORKDIR /home/user/app

# CPU-only PyTorch (the free CPU tier has no GPU), then the rest of the requirements
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch==@TORCH@ --index-url https://download.pytorch.org/whl/cpu && \\
    pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .
EXPOSE 7860
# The model (about 8 GB) and the BGE-M3 encoder are downloaded from the Hub at start-up into HF_HOME
CMD ["sh", "-c", "GRADIO_SERVER_PORT=${PORT:-7860} python app.py"]
"""


def write_docker(out: Path, model_repo: str) -> None:
    import torch

    (out / "Dockerfile").write_text(DOCKERFILE.replace("@MODEL_REPO@", model_repo)
                                    .replace("@TORCH@", torch.__version__.split("+")[0]), encoding="utf-8")
    (out / ".dockerignore").write_text("".join(p + "\n" for p in (".cache/", "__pycache__/", "*.pyc", ".venv/",
                                                                  "venv/", "data/", "models/", "node_modules/",
                                                                  ".git/")), encoding="utf-8")
    (out / "README.md").write_text(f"""---
title: Indic Climate Stance
emoji: 🌍
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
---

Stance of Hindi / Bengali comments toward "Climate change and global warming is a serious concern".
Drop a CSV or Excel file (id + text/comments) to get id,label predictions, or classify a single comment.
Model: https://huggingface.co/{model_repo}
""", encoding="utf-8")


if __name__ == "__main__":
    main()
