# cdvlm

Codec guided frame and token selection for video language models, from HEVC bitstreams.

The selectors read compressed domain signals (motion vectors, residual levels, intra and skip
flags, coding quadtree depth, picture size) and decide which frames and which patches an
unchanged video language model sees. No model is trained.

Graduation project, ITU Artificial Intelligence and Data Engineering, 2026/2027.
Student: Mehmet Oğuz Güneren. Advisor: Prof. Dr. Behçet Uğur Töreyin (SP4CING).

## Parts

| Path | What it does |
|---|---|
| `hm_patch/` | Patch for the HM 18.0 decoder: `CdStats` module and three hooks. Writes block statistics after entropy parsing. With `CD_PARSE_ONLY=1` reconstruction, deblocking and SAO are skipped. |
| `cdvlm/encode.py` | x265 transcoding at a fixed QP (random access or low delay), conformance check with the unmodified HM decoder. |
| `cdvlm/reader.py` | Runs the patched decoder and loads the statistics (17 channels per block, bits per CTU). |
| `cdvlm/signals.py` | Per frame signals and the combined novelty signal; resampling to the token grid. |
| `cdvlm/selector.py` | Frame selection at equal steps of cumulative novelty, shot based selection from codec scene cuts, optional snapping to random access pictures, patch masks. |
| `cdvlm/methods.py` | Named methods used in the experiments (`uniform`, `codec`, `codec_irap`, `bits`, ...). |
| `cdvlm/frames.py` | Pixel decoding of selected frames (PyAV), including a path that decodes random access pictures only. |
| `cdvlm/vlm.py` | Qwen3-VL runner: real time stamps for selected frames, token count, time to first token. |
| `cdvlm/proxy.py` | Pixel domain checks that need no language model (shot coverage, coverage error). |
| `cdvlm/nal.py`, `cdvlm/slicehdr.py` | NAL unit list, removal of non reference pictures, picture table from slice headers (no entropy decoding). |
| `cdvlm/tokendrop.py` | Removal of visual tokens before the language model of Qwen3-VL. |
| `tools/` | `build_hm.sh`, `prepare_subset.py`, `run_eval.py`, `summarize.py`, `run_proto.py`, `time_stages.py`, `make_colab.py`. |
| `notebooks/cdvlm_colab.ipynb` | Self contained Colab notebook for the GPU evaluation. |

## Quick start (Linux, x86)

```bash
pip install -r requirements.txt
tools/build_hm.sh                      # builds third_party/HM and third_party/HM-cd
python -m pytest -q                    # unit tests
python tools/prepare_subset.py --work work --short 40
python tools/run_eval.py --manifest work/manifest_ra_qp27.jsonl --out work/results.jsonl \
       --model Qwen/Qwen3-VL-2B-Instruct --methods uniform,shot,shot_irap,uniform+m50 --frames 8,16,32
python tools/summarize.py work/results.jsonl
```

`--model tiny-random` runs the whole pipeline with a tiny untrained network on a CPU. It checks
the plumbing; its answers mean nothing.

## Method names

A method is a frame selector with an optional token rule: `uniform`, `shot`, `shot_irap`, `shot_hdr`,
`codec`, `bits` and their `_irap` forms. The suffix `+m50` keeps 50 % of the visual tokens of every
frame group after the first and removes the rest after the vision encoder. The suffix `+p50` removes
the patches of these tokens before the vision encoder, so the vision encoder is cheaper too
(`cdvlm/vitdrop.py`). `tools/time_vision.py` times the vision encoder with and without patch removal.

## Statistics file

One record per picture: a header (POC, slice type, QP, NAL unit type, reference lists), the
bits of every CTU, and a grid of 17 values per block (default 16x16 luma samples):

`units, intra, skip, merge, bi, depth, trdepth, nonsquare, qp, mvx, mvy, mvmag,
coef_abs_y, coef_sq_y, coef_nnz_y, coef_abs_c, coef_nnz_c`

Motion is stored as displacement of the content per picture in display order, in luma samples.

## Notes

* The HM patch reads standard H.265 syntax only. The bitstream is never changed.
* The patched decoder was built and tested on Linux x86. HM uses SSE code, so a build on
  Apple silicon needs extra work; on a Mac only the model evaluation is expected to run.
* Video-MME videos are for research use only.
