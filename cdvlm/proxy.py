"""Pixel domain checks of a frame selection that need no language model.

These are proxies. They tell whether the selected frames cover the visual
content of a video; they do not replace question answering accuracy.
"""
from __future__ import annotations

import subprocess

import numpy as np


def thumbnails_ffmpeg(bitstream: str, width: int = 64, height: int = 36) -> np.ndarray:
    """Small grey copies of every frame, shape (T, height, width), decoded with the ffmpeg program."""
    cmd = ["ffmpeg", "-v", "error", "-i", bitstream, "-vf", f"scale={width}:{height}:flags=area,format=gray",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width)


def frame_difference(thumbs: np.ndarray) -> np.ndarray:
    """Mean absolute grey level change against the previous frame (first frame: 0)."""
    t = thumbs.astype(np.float32)
    d = np.zeros(len(t), dtype=np.float64)
    if len(t) > 1:
        d[1:] = np.abs(t[1:] - t[:-1]).mean(axis=(1, 2))
    return d


def shot_boundaries(diff: np.ndarray, factor: float = 6.0, floor: float = 12.0, min_len: int = 12) -> np.ndarray:
    """Indices of frames that start a new shot.

    A cut is a frame whose difference is above ``floor`` grey levels and above
    ``factor`` times the median of the 48 frames around it. Cuts closer than
    ``min_len`` frames to the previous cut are dropped.
    """
    n = len(diff)
    cuts = []
    for i in range(1, n):
        lo, hi = max(1, i - 24), min(n, i + 25)
        local = np.median(np.concatenate([diff[lo:i], diff[i + 1:hi]])) if hi - lo > 2 else 0.0
        if diff[i] > floor and diff[i] > factor * max(local, 0.5):
            if not cuts or i - cuts[-1] >= min_len:
                cuts.append(i)
    return np.asarray(cuts, dtype=np.int64)


def shot_coverage(selected: np.ndarray, cuts: np.ndarray, num_frames: int) -> float:
    """Share of shots that contain at least one selected frame."""
    edges = np.concatenate([[0], cuts, [num_frames]])
    shots = len(edges) - 1
    which = np.searchsorted(edges, np.asarray(selected), side="right") - 1
    return len(np.unique(which)) / shots if shots else 0.0


def coverage_error(thumbs: np.ndarray, selected: np.ndarray, step: int = 4) -> float:
    """Mean distance of every ``step``-th frame to its most similar selected frame (grey levels).

    Lower is better: every part of the video looks like one of the kept frames.
    """
    sel = thumbs[np.asarray(selected)].astype(np.float32).reshape(len(selected), -1)
    allf = thumbs[::step].astype(np.float32).reshape(-1, sel.shape[1])
    best = np.full(len(allf), np.inf, dtype=np.float32)
    for s in sel:
        best = np.minimum(best, np.abs(allf - s).mean(axis=1))
    return float(best.mean())


def redundancy(thumbs: np.ndarray, selected: np.ndarray) -> float:
    """Share of neighbouring selected frames that are near copies (mean difference below 4 grey levels)."""
    sel = thumbs[np.asarray(selected)].astype(np.float32)
    if len(sel) < 2:
        return 0.0
    d = np.abs(sel[1:] - sel[:-1]).mean(axis=(1, 2))
    return float((d < 4.0).mean())
