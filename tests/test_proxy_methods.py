import numpy as np
import pytest

from cdvlm.proxy import coverage_error, frame_difference, redundancy, shot_boundaries, shot_coverage


def make_shots(lengths, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for n in lengths:
        base = rng.integers(0, 255, (36, 64)).astype(np.float32)
        noise = rng.normal(0, 1.0, (n, 36, 64))
        parts.append(np.clip(base[None] + noise, 0, 255).astype(np.uint8))
    return np.concatenate(parts)


def test_shot_boundaries_found():
    thumbs = make_shots([100, 60, 140])
    cuts = shot_boundaries(frame_difference(thumbs))
    assert cuts.tolist() == [100, 160]


def test_shot_coverage():
    cuts = np.array([100, 160])
    assert shot_coverage(np.array([10, 20, 30]), cuts, 300) == pytest.approx(1 / 3)
    assert shot_coverage(np.array([10, 120, 299]), cuts, 300) == pytest.approx(1.0)


def test_coverage_error_prefers_one_frame_per_shot():
    thumbs = make_shots([100, 60, 140])
    good = coverage_error(thumbs, np.array([50, 130, 200]))
    bad = coverage_error(thumbs, np.array([10, 50, 90]))
    assert good < 3.0 < bad


def test_redundancy():
    thumbs = make_shots([100, 100])
    assert redundancy(thumbs, np.array([10, 20, 30])) == 1.0
    assert redundancy(thumbs, np.array([10, 150])) == 0.0


def test_parse_method():
    from cdvlm.methods import parse_method

    assert parse_method("uniform") == ("uniform", 1.0)
    assert parse_method("shot_irap+m50") == ("shot_irap", 0.5)
    for bad in ("nothing", "uniform+50", "uniform+m0", "uniform+m150"):
        with pytest.raises(ValueError):
            parse_method(bad)
