"""Video question answering evaluation: accuracy, tokens and latency per selection method.

Input is a manifest (JSON lines), one video per line:
  {"video": id, "bitstream": path.hevc, "stats": path.npz, "fps": 29.97,
   "questions": [{"question_id": .., "question": .., "options": [..], "answer": "C", ...}]}

For every video, frame budget and method the frames are selected from the
compressed domain statistics, decoded from the same HEVC stream, and passed
to the unchanged model. One JSON line per question is appended to the output,
so an interrupted run continues where it stopped.

usage: run_eval.py --manifest m.jsonl --out results.jsonl
                   [--model Qwen/Qwen3-VL-2B-Instruct] [--methods uniform,shot,shot_irap,uniform+m50]
                   [--frames 8,16,32] [--alpha 0.5] [--limit N]

A method is a frame selector (uniform, uniform_irap, codec, codec_irap, bits, bits_irap, shot,
shot_irap), optionally followed by "+mXX": keep XX percent of the visual tokens in every frame
group after the first, chosen by compressed domain change (for example shot_irap+m50).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402

from cdvlm.frames import decode_frames  # noqa: E402
from cdvlm.methods import parse_spec, select, token_masks  # noqa: E402
from cdvlm.reader import load_npz  # noqa: E402
from cdvlm.signals import frame_signals  # noqa: E402
from cdvlm.vlm import QwenRunner, build_prompt, tiny_random_runner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--methods", default="uniform,shot,shot_irap,codec_irap")
    ap.add_argument("--frames", default="8,16,32")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N videos")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    methods = [m for m in args.methods.split(",") if m]
    for m in methods:
        parse_spec(m)  # raises on a bad name
    budgets = [int(x) for x in args.frames.split(",")]
    videos = [json.loads(line) for line in open(args.manifest) if line.strip()]
    if args.limit:
        videos = videos[:args.limit]

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["question_id"], r["method"], r["frames"]))

    # "tiny-random" runs the whole pipeline with a tiny untrained network (smoke test on a CPU)
    runner = tiny_random_runner() if args.model == "tiny-random" else QwenRunner(args.model, device=args.device)
    meta = dict(runner.versions(), alpha=args.alpha)
    with open(os.path.splitext(args.out)[0] + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print("run:", meta, flush=True)

    with open(args.out, "a") as out:
        for vi, v in enumerate(videos):
            t_load = time.perf_counter()
            cd = load_npz(v["stats"])
            sig = frame_signals(cd)
            load_s = time.perf_counter() - t_load
            irap = np.flatnonzero(cd.is_irap)
            for n in budgets:
                for method in methods:
                    todo = [q for q in v["questions"] if (q["question_id"], method, n) not in done]
                    if not todo:
                        continue
                    name, keep_ratio, stage = parse_spec(method)
                    t_sel = time.perf_counter()
                    idx = select(name, cd, n, alpha=args.alpha, sig=sig)
                    masks = token_masks(cd, idx, keep_ratio)
                    select_s = time.perf_counter() - t_sel
                    key_only = name.endswith("_irap") and set(idx.tolist()).issubset(set(irap.tolist()))
                    frames, decode_s = decode_frames(v["bitstream"], idx, keyframes_only=key_only,
                                                     irap_index=irap if key_only else None)
                    for q in todo:
                        ans = runner.answer(frames, idx, v["fps"], cd.num_frames,
                                            build_prompt(q["question"], q["options"]), token_masks=masks,
                                            prune=stage or "post")
                        rec = {"video": v["video"], "question_id": q["question_id"], "duration": q.get("duration"),
                               "task_type": q.get("task_type"), "method": method, "frames": n,
                               "selected": idx.tolist(), "answer": q["answer"], "pred": ans.letter,
                               "correct": int(ans.letter == q["answer"]), "reply": ans.text,
                               "visual_tokens": ans.visual_tokens, "input_tokens": ans.input_tokens,
                               "vision_patches": ans.vision_patches,
                               "stats_load_s": load_s, "select_s": select_s, "decode_s": decode_s,
                               "preprocess_s": ans.preprocess_s, "first_token_s": ans.first_token_s,
                               "generate_s": ans.generate_s, "parse_s": v.get("parse_s")}
                        out.write(json.dumps(rec) + "\n")
                        out.flush()
            print(f"[{vi + 1}/{len(videos)}] {v['video']} done", flush=True)


if __name__ == "__main__":
    main()
