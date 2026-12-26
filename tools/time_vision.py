#!/usr/bin/env python3
"""Time the vision encoder of Qwen3-VL with and without patch removal.

The network has the real size of the chosen model but random weights (no weight
download): the running time does not depend on the weights. The numbers show how
the cost of the vision encoder follows the number of patches; they say nothing
about accuracy.

Example:
    python tools/time_vision.py --frames 4 --ratios 1.0,0.5,0.25 --repeat 2
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdvlm.vitdrop import prune_patches  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct", help="model whose vision config is used")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--height", type=int, default=448)
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--ratios", default="1.0,0.5,0.25", help="share of tokens kept in every frame group after the first")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the measurements as JSON lines")
    args = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoConfig, AutoProcessor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
    from transformers.video_utils import VideoMetadata

    if args.threads:
        torch.set_num_threads(args.threads)
    processor = AutoProcessor.from_pretrained(args.model)
    config = AutoConfig.from_pretrained(args.model).vision_config
    torch.manual_seed(0)
    visual = Qwen3VLVisionModel(config).eval()
    shim = SimpleNamespace(model=SimpleNamespace(visual=visual))

    rng = np.random.default_rng(0)
    frames = [Image.fromarray(rng.integers(0, 255, (args.height, args.width, 3), dtype=np.uint8)) for _ in range(args.frames)]
    meta = VideoMetadata(total_num_frames=args.frames * 30, fps=30.0, frames_indices=[i * 30 for i in range(args.frames)])
    messages = [{"role": "user", "content": [{"type": "video", "video": frames}, {"type": "text", "text": "x"}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt",
                                           processor_kwargs={"do_sample_frames": False, "video_metadata": meta})
    pixels, grid = inputs["pixel_values_videos"].type(visual.dtype), inputs["video_grid_thw"]
    groups, gh, gw = (int(x) for x in grid[0])
    th, tw = gh // 2, gw // 2
    params = sum(p.numel() for p in visual.parameters())
    print(f"vision encoder: depth {config.depth}, width {config.hidden_size}, {params / 1e6:.0f} M parameters; "
          f"{groups} frame groups of {th}x{tw} tokens, {pixels.shape[0]} patches; {torch.get_num_threads()} threads")

    rows = []
    for ratio in [float(x) for x in args.ratios.split(",")]:
        keep = np.ones((groups, th, tw), dtype=bool)
        if ratio < 1.0:
            for g in range(1, groups):
                flat = np.zeros(th * tw, dtype=bool)
                flat[rng.permutation(th * tw)[:max(1, round(ratio * th * tw))]] = True
                keep[g] = flat.reshape(th, tw)
        times = []
        with torch.inference_mode():
            for _ in range(args.repeat):
                t0 = time.perf_counter()
                if ratio >= 1.0:
                    visual(pixels, grid_thw=grid, return_dict=True)
                else:
                    with prune_patches(shim, keep.reshape(-1)):
                        visual(pixels, grid_thw=grid, return_dict=True)
                times.append(time.perf_counter() - t0)
        row = {"keep_ratio_after_first_group": ratio, "patches": int(keep.sum()) * 4,
               "share_of_patches": float(keep.mean()), "seconds_best": min(times),
               "seconds_median": statistics.median(times), "repeat": args.repeat, "frames": args.frames,
               "model": args.model, "threads": torch.get_num_threads()}
        rows.append(row)
        print(f"keep {ratio:4.2f} after the first group: {row['patches']:5d} patches ({row['share_of_patches']:.0%}), "
              f"best {row['seconds_best']:.2f} s, median {row['seconds_median']:.2f} s", flush=True)
    base = rows[0]["seconds_best"]
    for row in rows:
        row["time_share_of_full"] = row["seconds_best"] / base
        print(f"  {row['share_of_patches']:.0%} of the patches -> {row['time_share_of_full']:.0%} of the time")
    if args.out:
        with open(args.out, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
