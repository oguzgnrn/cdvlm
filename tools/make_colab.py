"""Build notebooks/cdvlm_colab.ipynb, a self contained Colab notebook.

The repository (package, tools, HM patch) is embedded in the notebook as a
base64 archive, so the notebook needs no other file.
"""
from __future__ import annotations

import base64
import io
import json
import os
import tarfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INCLUDE = ("cdvlm", "tools", "hm_patch", "tests", "README.md", "requirements.txt")


def repo_archive() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in INCLUDE:
            path = os.path.join(ROOT, name)
            if not os.path.exists(path):
                continue
            tar.add(path, arcname=os.path.join("cdvlm_repo", name),
                    filter=lambda ti: None if ("__pycache__" in ti.name or ti.name.endswith(".pyc")) else ti)
    return base64.b64encode(buf.getvalue()).decode()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def main():
    cells = [
        md("""
# Compressed domain frame selection for video language models

Runs the evaluation of the project on a Colab GPU.

1. Menu **Runtime → Change runtime type → T4 GPU**.
2. Menu **Runtime → Run all**.
3. When the last cell finishes, download `cdvlm_results.zip`.

What happens: a Video-MME subset is downloaded, encoded with x265, checked with the unmodified HM 18.0 decoder,
read with the patched HM decoder (compressed domain statistics, no pixel reconstruction), and then the unchanged
Qwen3-VL model answers the questions with frames from uniform sampling and from the codec guided selectors.

With `USE_DRIVE = True` all files are kept in Google Drive, so a second run continues where the first stopped.
"""),
        code("""
# ---- settings ----
N_SHORT   = 40          # short videos (under 2 minutes), 3 questions each
N_MEDIUM  = 0           # medium videos (4 to 15 minutes); they take much longer to encode
MODEL     = "Qwen/Qwen3-VL-2B-Instruct"   # or "Qwen/Qwen3-VL-4B-Instruct"
METHODS   = "uniform,shot,shot_irap,uniform+m50,uniform+p50,shot_irap+p50"   # +m50: tokens removed after the vision encoder; +p50: patches removed before it
FRAMES    = "8,16,32"
QP, GOP   = 27, "ra"
USE_DRIVE = True        # keep downloads, streams and results in Google Drive
DRY_RUN   = False       # True: tiny untrained model, 2 videos, checks the pipeline in a few minutes
"""),
        code("""
import os, subprocess, sys, time
WORK = "/content/cdvlm_work"
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = "/content/drive/MyDrive/cdvlm_work"
os.makedirs(WORK, exist_ok=True)
print("work directory:", WORK)
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "no GPU: set Runtime -> Change runtime type -> T4 GPU"
!ffmpeg -hide_banner -encoders 2>/dev/null | grep -c libx265
"""),
        code("""
%pip -q install "transformers==5.27.0" accelerate av remotezip pyarrow
"""),
        code("""
# unpack the project code that is embedded in this notebook
import base64, io, tarfile
REPO_B64 = "@@REPO@@"
tarfile.open(fileobj=io.BytesIO(base64.b64decode(REPO_B64)), mode="r:gz").extractall("/content", filter="data")
REPO = "/content/cdvlm_repo"
print(sorted(os.listdir(REPO)))
"""),
        code("""
# build the HM 18.0 decoders (reference and patched); about 5 minutes
t0 = time.time()
r = subprocess.run(["bash", f"{REPO}/tools/build_hm.sh", "/content/third_party"], capture_output=True, text=True)
print(r.stdout[-600:], r.stderr[-600:]); assert r.returncode == 0
HM_REF, HM_CD = "/content/third_party/HM/bin/TAppDecoderStatic", "/content/third_party/HM-cd/bin/TAppDecoderStatic"
print(f"built in {time.time() - t0:.0f} s")
"""),
        code("""
# unit tests of the package (about 20 s)
!cd {REPO} && python -m pytest -q 2>&1 | tail -3
"""),
        code("""
# download, encode, check and read the subset (cached; roughly 1.5 minutes per minute of video on Colab)
n_short, n_medium = (2, 0) if DRY_RUN else (N_SHORT, N_MEDIUM)
!cd {REPO} && python tools/prepare_subset.py --work {WORK} --short {n_short} --medium {n_medium} --qp {QP} --gop {GOP} --hm-ref {HM_REF} --hm-cd {HM_CD}
MANIFEST = f"{WORK}/manifest_{GOP}_qp{QP}.jsonl"
"""),
        code("""
# question answering with every method and frame budget (resumes if interrupted)
model = "tiny-random" if DRY_RUN else MODEL
RESULTS = f"{WORK}/results_{model.split('/')[-1]}_{GOP}_qp{QP}.jsonl"
!cd {REPO} && python tools/run_eval.py --manifest {MANIFEST} --out {RESULTS} --model {model} --methods {METHODS} --frames {FRAMES}
"""),
        code("""
!cd {REPO} && python tools/summarize.py {RESULTS}
"""),
        code("""
# pack the results for download
import glob, zipfile
out = "/content/cdvlm_results.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{WORK}/results_*.json*") + glob.glob(f"{WORK}/prepare_*.jsonl") + glob.glob(f"{WORK}/manifest_*.jsonl"):
        z.write(p, os.path.basename(p))
print(out, os.path.getsize(out) // 1024, "KB")
try:
    from google.colab import files
    files.download(out)
except Exception as exc:
    print("download it from the file browser on the left:", exc)
"""),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    text = json.dumps(nb, indent=1).replace("@@REPO@@", repo_archive())
    out = os.path.join(ROOT, "notebooks", "cdvlm_colab.ipynb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(text)
    print(out, os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
