"""Frame level and token level signals from compressed domain statistics.

Every signal comes from syntax that is available after entropy parsing:
prediction mode, skip flag, coding quadtree depth, motion vectors, QP and the
quantised coefficient levels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .reader import CH, CdStream

SIGNALS = ("intra_ratio", "nonskip_ratio", "mv_mag", "depth", "resid", "bits")


def qstep(qp: np.ndarray) -> np.ndarray:
    """H.265 quantiser step size for a luma QP."""
    return np.power(2.0, (np.asarray(qp, dtype=np.float64) - 4.0) / 6.0)


@dataclass
class FrameSignals:
    """One value per frame, display order."""

    intra_ratio: np.ndarray    # share of the picture area coded intra
    nonskip_ratio: np.ndarray  # share of the picture area that is not skipped
    mv_mag: np.ndarray         # mean motion magnitude over the picture, luma samples per picture
    depth: np.ndarray          # mean coding quadtree depth
    resid: np.ndarray          # mean dequantised |coefficient| per luma sample
    bits: np.ndarray           # coded bits per luma sample
    slice_type: np.ndarray
    is_irap: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k) for k in SIGNALS}


def block_maps(cd: CdStream) -> dict[str, np.ndarray]:
    """Per block maps, each of shape (T, bh, bw), normalised by block area."""
    g = cd.grid
    units = np.maximum(g[:, CH["units"]], 1.0)
    qp = g[:, CH["qp"]] / units
    resid = (g[:, CH["coef_abs_y"]] + g[:, CH["coef_abs_c"]]) * qstep(qp) / (units * 16.0)
    return {
        "intra": g[:, CH["intra"]] / units,
        "nonskip": 1.0 - g[:, CH["skip"]] / units,
        "mv_mag": g[:, CH["mvmag"]] / units,
        "mvx": g[:, CH["mvx"]] / units,
        "mvy": g[:, CH["mvy"]] / units,
        "depth": g[:, CH["depth"]] / units,
        "resid": resid,
        "qp": qp,
    }


def frame_signals(cd: CdStream) -> FrameSignals:
    """Collapse the block statistics to one value per frame."""
    g = cd.grid.astype(np.float64)
    units = np.maximum(g[:, CH["units"]].sum(axis=(1, 2)), 1.0)
    samples = units * 16.0
    qp_block = g[:, CH["qp"]] / np.maximum(g[:, CH["units"]], 1.0)
    resid = ((g[:, CH["coef_abs_y"]] + g[:, CH["coef_abs_c"]]) * qstep(qp_block)).sum(axis=(1, 2)) / samples
    return FrameSignals(
        intra_ratio=g[:, CH["intra"]].sum(axis=(1, 2)) / units,
        nonskip_ratio=1.0 - g[:, CH["skip"]].sum(axis=(1, 2)) / units,
        mv_mag=g[:, CH["mvmag"]].sum(axis=(1, 2)) / units,
        depth=g[:, CH["depth"]].sum(axis=(1, 2)) / units,
        resid=resid,
        bits=cd.ctu_bits.astype(np.float64).sum(axis=(1, 2)) / samples,
        slice_type=cd.slice_type,
        is_irap=cd.is_irap,
    )


def _robust_scale(x: np.ndarray) -> np.ndarray:
    """Scale a non negative signal by its 95th percentile and clip to [0, 1]."""
    x = np.asarray(x, dtype=np.float64)
    ref = np.percentile(x, 95) if x.size else 0.0
    if ref <= 0:
        return np.zeros_like(x)
    return np.clip(x / ref, 0.0, 1.0)


def mini_gop(slice_type: np.ndarray) -> int:
    """Typical distance between pictures that are not B pictures (1 for a low delay stream)."""
    anchors = np.flatnonzero(np.asarray(slice_type) != 0)
    if len(anchors) < 2:
        return 1
    return int(max(1, np.median(np.diff(anchors))))


def novelty(sig: FrameSignals, weights: dict[str, float] | None = None, smooth: int | None = None) -> np.ndarray:
    """New content per frame, a value in [0, 1] for every frame.

    Intra coded area and residual show content that the codec could not predict.
    Motion shows change that it could predict. Two effects of the GOP structure
    are removed before the terms are combined. Random access pictures are intra
    coded whatever the content is, so their value is replaced by the value of
    their neighbours. P pictures carry more residual and fewer skipped blocks
    than the B pictures between them, so every signal is averaged over one
    mini GOP (``smooth`` pictures; by default the distance between P pictures).
    """
    w = {"intra_ratio": 1.0, "resid": 1.0, "mv_mag": 1.0, "nonskip_ratio": 0.5}
    if weights:
        w.update(weights)
    if smooth is None:
        smooth = mini_gop(sig.slice_type)
    total = np.zeros(len(sig.intra_ratio), dtype=np.float64)
    wsum = 0.0
    for name, weight in w.items():
        if weight <= 0:
            continue
        x = np.asarray(getattr(sig, name), dtype=np.float64).copy()
        if name in ("intra_ratio", "resid", "nonskip_ratio", "bits"):
            x = _fill_irap(x, sig.is_irap)
        total += weight * _robust_scale(_smooth(x, smooth))
        wsum += weight
    return total / max(wsum, 1e-9)


def _smooth(x: np.ndarray, width: int) -> np.ndarray:
    """Centred moving average; the ends use the pictures that exist."""
    if width <= 1 or len(x) == 0:
        return x
    kernel = np.ones(width)
    return np.convolve(x, kernel, mode="same") / np.convolve(np.ones(len(x)), kernel, mode="same")


def _fill_irap(x: np.ndarray, is_irap: np.ndarray) -> np.ndarray:
    """Replace the value at random access pictures by the mean of the nearest other pictures."""
    x = x.copy()
    idx = np.flatnonzero(is_irap)
    n = len(x)
    for i in idx:
        left = i - 1
        while left >= 0 and is_irap[left]:
            left -= 1
        right = i + 1
        while right < n and is_irap[right]:
            right += 1
        vals = [x[j] for j in (left, right) if 0 <= j < n]
        x[i] = float(np.mean(vals)) if vals else 0.0
    return x


def to_token_grid(block_map: np.ndarray, block: int, token: int, height: int, width: int) -> np.ndarray:
    """Resample a (T, bh, bw) block map to the token grid of a model.

    ``token`` is the side of one visual token in luma samples (32 for Qwen3-VL).
    Values are averaged over the blocks that a token covers. ``token`` must be a
    multiple of ``block``.
    """
    if token % block != 0:
        raise ValueError("token size must be a multiple of the block size")
    f = token // block
    th, tw = -(-height // token), -(-width // token)
    t, bh, bw = block_map.shape
    pad_h, pad_w = th * f - bh, tw * f - bw
    if pad_h < 0 or pad_w < 0:
        raise ValueError("block map is larger than the token grid")
    padded = np.pad(block_map, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    return padded.reshape(t, th, f, tw, f).mean(axis=(2, 4))
