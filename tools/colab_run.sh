#!/usr/bin/env bash
# Run the whole evaluation on a Linux machine with a GPU, for example a Colab runtime.
#
#   bash tools/colab_run.sh             full run with the settings below (about 2 hours on a T4)
#   DRY_RUN=1 bash tools/colab_run.sh   2 videos and a tiny untrained model (about 10 minutes);
#                                       it checks the pipeline, its answers mean nothing
#
# Settings are environment variables. A second start continues where the first stopped.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-/content/cdvlm_work}"
THIRD="${THIRD:-/content/third_party}"
OUT_ZIP="${OUT_ZIP:-/content/cdvlm_results.zip}"
N_SHORT="${N_SHORT:-40}"          # short videos (under 2 minutes), 3 questions each
N_MEDIUM="${N_MEDIUM:-0}"         # medium videos (4 to 15 minutes)
MODEL="${MODEL:-Qwen/Qwen3-VL-2B-Instruct}"
METHODS="${METHODS:-uniform,shot,shot_irap,uniform+m50,uniform+p50,shot_irap+p50}"
FRAMES="${FRAMES:-8,16,32}"
QP="${QP:-27}"
GOP="${GOP:-ra}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_TESTS="${SKIP_TESTS:-0}"
PIP_FLAGS="${PIP_FLAGS:-}"
PY="${PY:-python3}"

step() { echo; echo "=== $(date +%H:%M:%S) $* ==="; }
mkdir -p "$WORK"

step "machine"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU found (fine for DRY_RUN=1)"
echo "cores: $(nproc)"
ENCODERS="$(ffmpeg -hide_banner -encoders 2>/dev/null || true)"   # no pipe: grep -q would break it under pipefail
case "$ENCODERS" in *libx265*) ;; *) echo "ffmpeg has no libx265 encoder"; exit 1 ;; esac

step "python packages"
# shellcheck disable=SC2086
"$PY" -m pip -q install $PIP_FLAGS "transformers==5.27.0" accelerate av remotezip pyarrow pytest

step "HM 18.0 decoders (reference and patched)"
bash "$ROOT/tools/build_hm.sh" "$THIRD"
HM_REF="$THIRD/HM/bin/TAppDecoderStatic"
HM_CD="$THIRD/HM-cd/bin/TAppDecoderStatic"

if [ "$SKIP_TESTS" != "1" ]; then
  step "unit tests"
  (cd "$ROOT" && "$PY" -m pytest -q 2>&1 | tail -3)
fi

if [ "$DRY_RUN" = "1" ]; then
  N_SHORT=2; N_MEDIUM=0; MODEL="tiny-random"
fi
MANIFEST="$WORK/manifest_${GOP}_qp${QP}.jsonl"
RESULTS="$WORK/results_$(basename "$MODEL")_${GOP}_qp${QP}.jsonl"

step "subset: download, encode, check on the reference decoder, read the statistics"
(cd "$ROOT" && "$PY" tools/prepare_subset.py --work "$WORK" --short "$N_SHORT" --medium "$N_MEDIUM" \
    --qp "$QP" --gop "$GOP" --hm-ref "$HM_REF" --hm-cd "$HM_CD")

step "question answering: model $MODEL, methods $METHODS, frames $FRAMES"
(cd "$ROOT" && "$PY" tools/run_eval.py --manifest "$MANIFEST" --out "$RESULTS" --model "$MODEL" \
    --methods "$METHODS" --frames "$FRAMES")

step "summary"
(cd "$ROOT" && "$PY" tools/summarize.py "$RESULTS" | tee "$WORK/summary_$(basename "$MODEL").txt")

step "pack the results"
rm -f "$OUT_ZIP"
(cd "$WORK" && zip -q -j "$OUT_ZIP" results_*.json* prepare_*.jsonl manifest_*.jsonl summary_*.txt)
ls -la "$OUT_ZIP"
echo "result lines: $(wc -l < "$RESULTS")"
echo "DONE"
