"""Frame selection and patch masking from compressed domain signals.

No model is trained. The frame selector spends the frame budget where the
codec reports new content; the patch selector hides tokens whose blocks did
not change since the previous kept frame.
"""
from __future__ import annotations

import numpy as np

from .reader import CdStream
from .signals import block_maps, to_token_grid


def select_uniform(num_frames: int, n: int) -> np.ndarray:
    """Baseline: the centre frame of ``n`` equal time segments."""
    if num_frames <= 0 or n <= 0:
        return np.zeros(0, dtype=np.int64)
    n = min(n, num_frames)
    idx = np.floor((np.arange(n) + 0.5) * num_frames / n).astype(np.int64)
    return np.clip(idx, 0, num_frames - 1)


def select_novelty(novelty: np.ndarray, n: int, alpha: float = 0.5,
                   candidates: np.ndarray | None = None) -> np.ndarray:
    """Pick ``n`` frames at equal steps of cumulative novelty.

    Each frame gets the weight ``(1 - alpha) * novelty / mean(novelty) + alpha``.
    With ``alpha = 1`` the result is uniform sampling; with ``alpha = 0`` segments
    without new content get no frame at all. ``candidates`` restricts the choice
    to given frames (for example random access pictures, which can be decoded
    alone); each target is moved to the nearest unused candidate.
    """
    novelty = np.asarray(novelty, dtype=np.float64)
    t = len(novelty)
    if t == 0 or n <= 0:
        return np.zeros(0, dtype=np.int64)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    n = min(n, t)
    mean = novelty.mean()
    weight = np.full(t, 1.0) if mean <= 0 else (1.0 - alpha) * novelty / mean + alpha
    cdf = np.cumsum(weight)
    cdf /= cdf[-1]
    targets = (np.arange(n) + 0.5) / n
    idx = np.clip(np.searchsorted(cdf, targets, side="left"), 0, t - 1)
    idx = _make_unique(idx, t)
    if candidates is not None:
        idx = _snap(idx, np.asarray(candidates, dtype=np.int64))
    return np.sort(idx)


def _make_unique(idx: np.ndarray, t: int) -> np.ndarray:
    """Turn a non decreasing index list into a strictly increasing one inside [0, t)."""
    idx = idx.astype(np.int64).copy()
    for i in range(1, len(idx)):
        if idx[i] <= idx[i - 1]:
            idx[i] = idx[i - 1] + 1
    over = idx[-1] - (t - 1)
    if over > 0:
        idx -= over
        for i in range(len(idx) - 2, -1, -1):
            if idx[i] >= idx[i + 1]:
                idx[i] = idx[i + 1] - 1
    return np.clip(idx, 0, t - 1)


def _snap(idx: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Move every index to the nearest candidate that is still free."""
    candidates = np.unique(candidates)
    if len(candidates) == 0:
        return idx
    free = np.ones(len(candidates), dtype=bool)
    out = []
    for i in idx:
        if not free.any():
            out.append(int(i))  # more targets than candidates: keep the unsnapped frame
            continue
        dist = np.abs(candidates - i).astype(np.float64)
        dist[~free] = np.inf
        j = int(np.argmin(dist))
        free[j] = False
        out.append(int(candidates[j]))
    return np.unique(np.asarray(out, dtype=np.int64))


def shot_cuts(intra_ratio: np.ndarray, is_irap: np.ndarray, threshold: float = 0.9, min_len: int = 8) -> np.ndarray:
    """Frames that start a new shot, found in the compressed domain.

    A picture that is not a random access picture but is coded almost fully
    intra means that the encoder could not predict it from earlier pictures: a
    scene cut. Random access pictures are intra coded for every content, so they
    are ignored here. Cuts closer than ``min_len`` frames to the previous cut are
    merged into it. The threshold 0.9 was chosen on four Video-MME clips at QP
    22 to 37: lower values find more cuts at low QP than at high QP, because the
    encoder uses more intra blocks in moving areas when the quality is high.
    """
    x = np.asarray(intra_ratio, dtype=np.float64).copy()
    x[np.asarray(is_irap, dtype=bool)] = 0.0
    cuts = []
    for i in np.flatnonzero(x > threshold):
        if i > 0 and (not cuts or i - cuts[-1] >= min_len):
            cuts.append(int(i))
    return np.asarray(cuts, dtype=np.int64)


def header_cuts(slice_type: np.ndarray, is_irap: np.ndarray, min_len: int = 8) -> np.ndarray:
    """Scene cuts from slice headers only: I pictures that are not random access pictures.

    An encoder with scene cut detection (x265, random access) codes the first
    picture of a new shot as an I picture. The slice type stands in the slice
    header, so no entropy decoding is needed. A low delay stream may carry no
    such pictures; then :func:`shot_cuts` (parsed intra share) is the fallback.
    """
    idx = np.flatnonzero((np.asarray(slice_type) == 2) & ~np.asarray(is_irap, dtype=bool))
    cuts = []
    for i in idx:
        if i > 0 and (not cuts or i - cuts[-1] >= min_len):
            cuts.append(int(i))
    return np.asarray(cuts, dtype=np.int64)


def select_shots(num_frames: int, cuts: np.ndarray, n: int, candidates: np.ndarray | None = None) -> np.ndarray:
    """Spend the frame budget shot by shot.

    Every shot gets one frame first, the longest shots first when there are
    more shots than frames. Frames that are left are given to the shots in
    proportion to their length. Inside a shot the frames sit at the centres of
    equal parts. With ``candidates`` a frame moves to the nearest candidate in
    the same shot, if the shot has one.
    """
    if num_frames <= 0 or n <= 0:
        return np.zeros(0, dtype=np.int64)
    n = min(n, num_frames)
    edges = np.concatenate([[0], np.asarray(cuts, dtype=np.int64), [num_frames]])
    edges = np.unique(edges)
    starts, ends = edges[:-1], edges[1:]
    length = (ends - starts).astype(np.float64)
    shots = len(starts)
    count = np.zeros(shots, dtype=np.int64)
    if shots >= n:
        order = np.lexsort((np.arange(shots), -length))  # longest first, earlier shot wins a tie
        count[order[:n]] = 1
    else:
        count[:] = 1
        extra = n - shots
        # largest remainder method on the shot lengths; a shot never gets more frames than it has
        quota = extra * length / length.sum()
        add = np.minimum(np.floor(quota).astype(np.int64), (ends - starts) - 1)
        count += add
        left = n - int(count.sum())
        rem = quota - np.floor(quota)
        while left > 0:
            room = count < (ends - starts)
            if not room.any():
                break
            j = int(np.argmax(np.where(room, rem + length / length.sum(), -np.inf)))
            count[j] += 1
            rem[j] = -1.0
            left -= 1
            if (rem[room] < 0).all():
                rem = quota - np.floor(quota)
    cand = None if candidates is None else np.unique(np.asarray(candidates, dtype=np.int64))
    out = []
    for s, e, k in zip(starts, ends, count):
        if k == 0:
            continue
        picks = np.floor(s + (np.arange(k) + 0.5) * (e - s) / k).astype(np.int64)
        picks = _make_unique(picks - s, e - s) + s
        if cand is not None:
            inside = cand[(cand >= s) & (cand < e)]
            if len(inside) >= k:
                picks = _snap(picks, inside)
        out.extend(int(p) for p in picks)
    return np.unique(np.asarray(out, dtype=np.int64))


def token_change(cd: CdStream, kept: np.ndarray, token: int = 32, mv_scale: float = 1.0) -> np.ndarray:
    """Change of every token since the previous kept frame, shape (len(kept), th, tw).

    For one coded picture a block counts as changed by the larger of two terms:
    the share of its area that is not skipped, and its mean motion in luma
    samples per picture divided by ``mv_scale`` (clipped to 1). Between two kept
    frames the per picture values are combined as ``1 - prod(1 - change)``, so a
    token stays near 0 only if it was static in every picture in between. The
    first kept frame has no predecessor and gets the value 1 everywhere.
    """
    kept = np.asarray(kept, dtype=np.int64)
    maps = block_maps(cd)
    per_frame = np.maximum(maps["nonskip"], np.clip(maps["mv_mag"] / mv_scale, 0.0, 1.0))
    per_token = to_token_grid(per_frame, cd.block, token, cd.height, cd.width)
    out = np.ones((len(kept),) + per_token.shape[1:], dtype=np.float64)
    for i in range(1, len(kept)):
        lo, hi = int(kept[i - 1]) + 1, int(kept[i]) + 1
        static = np.prod(1.0 - np.clip(per_token[lo:hi], 0.0, 1.0), axis=0)
        out[i] = 1.0 - static
    return out


def patch_masks(change: np.ndarray, keep_ratio: float, refresh: int = 0) -> np.ndarray:
    """Boolean keep masks from token change maps.

    ``keep_ratio`` is the share of tokens kept in every frame after the first.
    The tokens with the largest change are kept. With ``refresh = k`` every
    k-th kept frame keeps all its tokens, so the model sees the full scene again.
    """
    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError("keep_ratio must be in (0, 1]")
    n, th, tw = change.shape
    masks = np.zeros((n, th, tw), dtype=bool)
    k = max(1, int(round(keep_ratio * th * tw)))
    for i in range(n):
        if i == 0 or (refresh > 0 and i % refresh == 0):
            masks[i] = True
            continue
        flat = change[i].ravel()
        order = np.argsort(-flat, kind="stable")
        keep = np.zeros(th * tw, dtype=bool)
        keep[order[:k]] = True
        masks[i] = keep.reshape(th, tw)
    return masks


def group_masks(change: np.ndarray, keep_ratio: float, group: int = 2, refresh: int = 0) -> np.ndarray:
    """Keep masks for a model that joins ``group`` consecutive frames into one set of tokens.

    Qwen3-VL joins two frames. A token of a frame group counts as changed if it
    changed in any frame of the group (``1 - prod(1 - change)``). The first group
    keeps all tokens; the other groups keep the ``keep_ratio`` share with the
    largest change. Returns an array of shape (groups, th, tw).
    """
    n, th, tw = change.shape
    pad = (-n) % group
    if pad:  # the processor repeats the last frame to fill the last group
        change = np.concatenate([change, np.zeros((pad, th, tw), dtype=change.dtype)])
    grouped = 1.0 - np.prod(1.0 - np.clip(change.reshape(-1, group, th, tw), 0.0, 1.0), axis=1)
    return patch_masks(grouped, keep_ratio, refresh=refresh)
