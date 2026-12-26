"""Named frame selection methods used in the experiments.

Every method maps (statistics, frame budget) to a sorted list of display
indices. ``uniform`` is the baseline of the project charter.
"""
from __future__ import annotations

import numpy as np

from .reader import CdStream
from .selector import header_cuts, select_novelty, select_shots, select_uniform, shot_cuts
from .signals import FrameSignals, _robust_scale, frame_signals, novelty

METHODS = ("uniform", "codec", "codec_irap", "uniform_irap", "bits", "bits_irap", "shot", "shot_irap",
           "shot_hdr", "shot_hdr_irap")


def bits_novelty(sig: FrameSignals) -> np.ndarray:
    """Novelty from picture sizes only (no entropy decoding is needed for this signal).

    Random access pictures are large whatever they show, so their value is
    replaced by the mean of their neighbours; then the sizes are averaged over
    one mini GOP, because P pictures are larger than B pictures.
    """
    from .signals import _fill_irap, _smooth, mini_gop

    x = _fill_irap(np.asarray(sig.bits, dtype=np.float64), sig.is_irap)
    return _robust_scale(_smooth(x, mini_gop(sig.slice_type)))


def select(method: str, cd: CdStream, n: int, alpha: float = 0.5, sig: FrameSignals | None = None) -> np.ndarray:
    """Select ``n`` frames with the named method."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    t = cd.num_frames
    irap = np.flatnonzero(cd.is_irap)
    if method == "uniform":
        return select_uniform(t, n)
    if method == "uniform_irap":
        return select_novelty(np.ones(t), n, alpha=1.0, candidates=irap)
    if method.startswith("shot_hdr"):  # slice headers only: no entropy decoding is needed for this method
        cuts = header_cuts(cd.slice_type, cd.is_irap)
        return select_shots(t, cuts, n, candidates=irap if method.endswith("_irap") else None)
    sig = sig or frame_signals(cd)
    if method.startswith("shot"):
        cuts = shot_cuts(sig.intra_ratio, sig.is_irap)
        return select_shots(t, cuts, n, candidates=irap if method.endswith("_irap") else None)
    nov = bits_novelty(sig) if method.startswith("bits") else novelty(sig)
    cand = irap if method.endswith("_irap") else None
    return select_novelty(nov, n, alpha=alpha, candidates=cand)


def parse_spec(spec: str) -> tuple[str, float, str | None]:
    """Split a method name into the frame method, the share of tokens kept and the removal stage.

    ``"shot_irap+m50"`` keeps 50 % of the tokens and removes the rest after the
    vision encoder (stage ``"post"``). ``"shot+p50"`` removes their patches
    before the vision encoder (stage ``"pre"``). Without a suffix every token
    is kept and the stage is ``None``.
    """
    name, _, mask = spec.partition("+")
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}; choose from {METHODS}")
    if not mask:
        return name, 1.0, None
    stages = {"m": "post", "p": "pre"}
    if not (mask[:1] in stages and mask[1:].isdigit() and 0 < int(mask[1:]) <= 100):
        raise ValueError(f"bad mask suffix {mask!r}; use for example +m50 or +p50")
    return name, int(mask[1:]) / 100.0, stages[mask[0]]


def parse_method(spec: str) -> tuple[str, float]:
    """Frame method and share of tokens kept (see ``parse_spec``)."""
    name, ratio, _ = parse_spec(spec)
    return name, ratio


def token_masks(cd: CdStream, kept: np.ndarray, keep_ratio: float, token: int = 32, group: int = 2):
    """Keep masks per frame group for the kept frames, or ``None`` when every token is kept."""
    from .selector import group_masks, token_change

    if keep_ratio >= 1.0:
        return None
    return group_masks(token_change(cd, kept, token=token), keep_ratio, group=group)
