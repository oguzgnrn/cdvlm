"""Pixel decoding of selected frames from an HEVC stream (PyAV, bundled FFmpeg)."""
from __future__ import annotations

import time

import numpy as np


def decode_frames(bitstream: str, indices, keyframes_only: bool = False, irap_index=None):
    """Decode the frames with the given display indices.

    Returns ``(images, seconds)``; the images are PIL RGB images in the order
    of ``indices``. With ``keyframes_only=True`` only random access pictures are
    decoded (every other picture is dropped before reconstruction), which is
    much cheaper; then every index must be a random access picture and
    ``irap_index`` must list the display indices of all random access pictures
    in the stream.
    """
    import av

    indices = [int(i) for i in indices]
    wanted = set(indices)
    if keyframes_only:
        if irap_index is None:
            raise ValueError("irap_index is needed with keyframes_only")
        irap_index = [int(i) for i in irap_index]
        if not wanted.issubset(irap_index):
            raise ValueError("keyframes_only: every index must be a random access picture")
    found = {}
    last = max(wanted) if wanted else -1
    t0 = time.perf_counter()
    with av.open(bitstream) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if keyframes_only:
            stream.codec_context.skip_frame = "NONKEY"
        for n, frame in enumerate(container.decode(stream)):
            display = irap_index[n] if keyframes_only else n
            if display in wanted:
                found[display] = frame.to_image()
            if display >= last:
                break
    seconds = time.perf_counter() - t0
    missing = wanted - set(found)
    if missing:
        raise RuntimeError(f"frames not found in the stream: {sorted(missing)[:5]}")
    return [found[i] for i in indices], seconds


def count_frames(bitstream: str, keyframes_only: bool = False) -> int:
    """Number of pictures that the decoder outputs."""
    import av

    n = 0
    with av.open(bitstream) as container:
        stream = container.streams.video[0]
        if keyframes_only:
            stream.codec_context.skip_frame = "NONKEY"
        for _ in container.decode(stream):
            n += 1
    return n


def thumbnails(bitstream: str, size=(64, 36), step: int = 1) -> np.ndarray:
    """Small grey copies of every ``step``-th frame, shape (T, h, w), for pixel domain checks."""
    import av

    out = []
    with av.open(bitstream) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for n, frame in enumerate(container.decode(stream)):
            if n % step:
                continue
            out.append(frame.reformat(width=size[0], height=size[1], format="gray").to_ndarray())
    return np.stack(out) if out else np.zeros((0, size[1], size[0]), dtype=np.uint8)
