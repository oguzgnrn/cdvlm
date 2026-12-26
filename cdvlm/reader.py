"""Compressed domain reader.

Runs the patched HM decoder on an HEVC bitstream and loads the per picture
statistics that it writes. With ``parse_only=True`` the decoder stops after
entropy parsing, so no pixel is reconstructed.

The binary layout is defined in ``hm_patch/CdStats.cpp``.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import time
from dataclasses import dataclass

import numpy as np

CHANNELS = (
    "units", "intra", "skip", "merge", "bi", "depth", "trdepth", "nonsquare", "qp",
    "mvx", "mvy", "mvmag", "coef_abs_y", "coef_sq_y", "coef_nnz_y", "coef_abs_c", "coef_nnz_c",
)
CH = {name: i for i, name in enumerate(CHANNELS)}
MAX_REFS = 16
SLICE_TYPES = {0: "B", 1: "P", 2: "I"}

_HEADER_FIELDS = [
    ("magic", "S4"), ("header_bytes", "<i4"), ("poc", "<i4"), ("decode_order", "<i4"),
    ("slice_type", "<i4"), ("temporal_id", "<i4"), ("slice_qp", "<i4"), ("nal_unit_type", "<i4"),
    ("is_referenced", "<i4"), ("width", "<i4"), ("height", "<i4"), ("block", "<i4"),
    ("bw", "<i4"), ("bh", "<i4"), ("ctu_size", "<i4"), ("ctu_w", "<i4"), ("ctu_h", "<i4"),
    ("num_channels", "<i4"), ("num_ref", "<i4", (2,)), ("ref_poc", "<i4", (2, MAX_REFS)),
]
HEADER_DTYPE = np.dtype(_HEADER_FIELDS)


@dataclass
class CdStream:
    """Statistics of one bitstream. All arrays are in display order."""

    width: int
    height: int
    block: int
    poc: np.ndarray            # (T,) picture order count as coded
    display_index: np.ndarray  # (T,) 0..T-1, position in display order
    decode_order: np.ndarray   # (T,) position in the bitstream
    slice_type: np.ndarray     # (T,) 0 = B, 1 = P, 2 = I
    temporal_id: np.ndarray    # (T,)
    slice_qp: np.ndarray       # (T,)
    nal_unit_type: np.ndarray  # (T,)
    is_irap: np.ndarray        # (T,) bool, random access point
    ctu_bits: np.ndarray       # (T, ctu_h, ctu_w) bits per CTU
    grid: np.ndarray           # (T, C, bh, bw) block statistics, see CHANNELS
    ref_poc: np.ndarray        # (T, 2, MAX_REFS)
    num_ref: np.ndarray        # (T, 2)

    @property
    def num_frames(self) -> int:
        return int(self.poc.shape[0])

    def channel(self, name: str) -> np.ndarray:
        return self.grid[:, CH[name]]


def load_cds(path: str) -> CdStream:
    """Load a statistics file written by the patched decoder."""
    size = os.path.getsize(path)
    if size < HEADER_DTYPE.itemsize:
        raise ValueError(f"{path}: file too small ({size} bytes)")
    head = np.fromfile(path, dtype=HEADER_DTYPE, count=1)[0]
    if head["magic"] != b"CDS1":
        raise ValueError(f"{path}: bad magic {head['magic']!r}")
    if head["header_bytes"] != HEADER_DTYPE.itemsize:
        raise ValueError("header size mismatch between decoder and reader")
    c, bh, bw = int(head["num_channels"]), int(head["bh"]), int(head["bw"])
    ch, cw = int(head["ctu_h"]), int(head["ctu_w"])
    if c != len(CHANNELS):
        raise ValueError(f"decoder wrote {c} channels, reader expects {len(CHANNELS)}")
    rec = np.dtype([("h", HEADER_DTYPE), ("ctu_bits", "<i4", (ch, cw)), ("grid", "<f4", (c, bh, bw))])
    if size % rec.itemsize != 0:
        raise ValueError(f"{path}: size {size} is not a multiple of the record size {rec.itemsize}")
    data = np.fromfile(path, dtype=rec)
    h = data["h"]
    if not (h["magic"] == b"CDS1").all():
        raise ValueError(f"{path}: corrupt record")

    # POC restarts at every IDR picture. Build a display index that keeps growing.
    nal = h["nal_unit_type"]
    poc = h["poc"].astype(np.int64)
    is_idr = (nal == 19) | (nal == 20)
    offset = np.zeros(len(poc), dtype=np.int64)
    base, top = 0, -1
    for i in range(len(poc)):
        if is_idr[i] and i > 0:
            base = top + 1
        offset[i] = base
        top = max(top, base + poc[i])
    order_key = offset + poc
    order = np.argsort(order_key, kind="stable")
    data = data[order]
    h = data["h"]
    nal = h["nal_unit_type"]
    return CdStream(
        width=int(head["width"]), height=int(head["height"]), block=int(head["block"]),
        poc=h["poc"].copy(), display_index=np.arange(len(data)), decode_order=h["decode_order"].copy(),
        slice_type=h["slice_type"].copy(), temporal_id=h["temporal_id"].copy(), slice_qp=h["slice_qp"].copy(),
        nal_unit_type=nal.copy(), is_irap=(nal >= 16) & (nal <= 23),
        ctu_bits=data["ctu_bits"].copy(), grid=data["grid"].copy(),
        ref_poc=h["ref_poc"].copy(), num_ref=h["num_ref"].copy(),
    )


_NPZ_KEYS = ("poc", "decode_order", "slice_type", "temporal_id", "slice_qp", "nal_unit_type", "is_irap",
             "ctu_bits", "grid", "ref_poc", "num_ref")


def save_npz(cd: CdStream, path: str) -> None:
    """Store the statistics as a compressed npz file (already in display order)."""
    np.savez_compressed(path, width=cd.width, height=cd.height, block=cd.block,
                        **{k: getattr(cd, k) for k in _NPZ_KEYS})


def load_npz(path: str) -> CdStream:
    """Load statistics stored by :func:`save_npz`."""
    with np.load(path) as z:
        arrays = {k: z[k] for k in _NPZ_KEYS}
        width, height, block = int(z["width"]), int(z["height"]), int(z["block"])
    return CdStream(width=width, height=height, block=block,
                    display_index=np.arange(len(arrays["poc"])), **arrays)


def read_bitstream(bitstream: str, decoder: str, block: int = 16, parse_only: bool = True,
                   keep: str | None = None) -> tuple[CdStream, float]:
    """Run the patched HM decoder and return (statistics, seconds).

    ``decoder`` is the path of the patched ``TAppDecoderStatic``. ``keep`` is an
    optional path where the raw statistics file is kept.
    """
    tmp = None
    if keep is None:
        fd, tmp = tempfile.mkstemp(suffix=".cds")
        os.close(fd)
    out = keep or tmp
    env = dict(os.environ)
    env["CD_STATS_FILE"] = out
    env["CD_BLOCK"] = str(block)
    env["CD_PARSE_ONLY"] = "1" if parse_only else "0"
    t0 = time.perf_counter()
    proc = subprocess.run([decoder, "-b", bitstream, "-d", "0"], env=env, capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    try:
        if proc.returncode != 0:
            raise RuntimeError(f"decoder failed ({proc.returncode}): {proc.stderr[-500:]}")
        return load_cds(out), seconds
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
