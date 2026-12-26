# Notes for coding agents

Graduation project of Mehmet Oğuz Güneren (ITU, advisor Prof. Dr. Behçet Uğur Töreyin):
compressed domain frame and token selection for video language models from HEVC bitstreams.
`README.md` explains the code. The user speaks Turkish; answer him in short, plain Turkish.

## Task: "Colab koşusu" (first accuracy run on a Colab GPU)

Goal: run the evaluation on the user's Colab GPU and bring the result files back into this
repository. The user wants no questions. If something needs a click from him, say what to
click in one sentence and go on.

What the user has already done: a Colab notebook is open in his browser and connected to a
GPU runtime (T4 or L4). The `colab-mcp` server is added to Claude Code.

Steps:

1. Connect to the notebook with the colab-mcp tool that opens the browser connection. If it
   fails, tell the user to click the Colab tab and accept the connection dialog, then try
   again (at most three times).
2. Run these cells in the notebook, one after the other:
   1. `!git clone --depth 1 https://github.com/oguzgnrn/cdvlm /content/cdvlm 2>&1 | tail -1; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`
   2. Dry run, about 10 minutes. It must end with the line `DONE`:
      `!cd /content/cdvlm && DRY_RUN=1 bash tools/colab_run.sh > /content/dry.log 2>&1; tail -n 25 /content/dry.log`
   3. Full run in the background (about 2 hours on a T4):
      ```python
      import subprocess
      p = subprocess.Popen("cd /content/cdvlm && bash tools/colab_run.sh > /content/run.log 2>&1",
                           shell=True, start_new_session=True)
      print(p.pid)
      ```
   4. Look at the progress every 10 minutes until the log ends with `DONE`:
      `!tail -n 6 /content/run.log; wc -l /content/cdvlm_work/results_*.jsonl 2>/dev/null`
      A full run writes 2160 result lines (40 videos, 3 questions, 3 frame budgets, 6 methods).
   5. `!cat /content/cdvlm_work/summary_*.txt`
   6. Download the results to the user's computer:
      ```python
      from google.colab import files
      files.download("/content/cdvlm_results.zip")
      ```
3. Bring the results back. The file lands in `~/Downloads/cdvlm_results.zip`. Unzip it into
   `results/colab_<date>/` in this repository, commit on the branch `results-colab` and push
   that branch. Open no pull request.
4. Report in Turkish: the summary table as it was printed, the GPU name, the run time, and
   that the branch is pushed.

Rules:

* Do not change the method code (`cdvlm/`, `tools/`) during this task. If a step fails, show
  the last 30 lines of the log and stop.
* Never put a token or a password into a notebook cell.
* Report numbers as measured. Do not round them into a better story.
* Settings can be changed with environment variables in front of the command, for example
  `N_SHORT=20` or `MODEL=Qwen/Qwen3-VL-4B-Instruct` (see the head of `tools/colab_run.sh`).
