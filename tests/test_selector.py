import numpy as np
import pytest

from cdvlm.selector import header_cuts, patch_masks, select_novelty, select_shots, select_uniform, shot_cuts


def test_uniform_count_order_range():
    idx = select_uniform(1000, 16)
    assert len(idx) == 16
    assert (np.diff(idx) > 0).all()
    assert idx[0] >= 0 and idx[-1] < 1000


def test_uniform_more_frames_than_video():
    idx = select_uniform(5, 16)
    assert list(idx) == [0, 1, 2, 3, 4]


def test_uniform_empty():
    assert len(select_uniform(0, 8)) == 0


def test_novelty_alpha_one_is_uniform():
    rng = np.random.default_rng(0)
    nov = rng.random(900)
    a = select_novelty(nov, 16, alpha=1.0)
    b = select_uniform(900, 16)
    assert np.abs(a - b).max() <= 1


def test_novelty_constant_is_uniform():
    a = select_novelty(np.full(900, 0.3), 16, alpha=0.0)
    b = select_uniform(900, 16)
    assert np.abs(a - b).max() <= 1


def test_novelty_all_zero_is_uniform():
    a = select_novelty(np.zeros(900), 16, alpha=0.0)
    assert np.abs(a - select_uniform(900, 16)).max() <= 1


def test_novelty_follows_new_content():
    nov = np.zeros(1000)
    nov[500:] = 1.0
    idx = select_novelty(nov, 10, alpha=0.0)
    assert (idx >= 499).all()
    half = select_novelty(nov, 10, alpha=0.5)
    # alpha = 0.5: the static half has weight 0.5 per frame, the active half 1.5
    assert (half < 500).sum() in (2, 3)


def test_novelty_unique_and_bounded():
    nov = np.zeros(50)
    nov[10] = 100.0  # one spike would attract every target
    idx = select_novelty(nov, 8, alpha=0.0)
    assert len(np.unique(idx)) == 8
    assert idx.min() >= 0 and idx.max() < 50


def test_novelty_spike_at_end_stays_in_range():
    nov = np.zeros(50)
    nov[49] = 100.0
    idx = select_novelty(nov, 8, alpha=0.0)
    assert len(np.unique(idx)) == 8
    assert idx.max() == 49 and idx.min() >= 0


def test_snap_to_candidates():
    nov = np.ones(640)
    cand = np.arange(0, 640, 64)
    idx = select_novelty(nov, 8, alpha=1.0, candidates=cand)
    assert set(idx).issubset(set(cand))
    assert len(idx) == 8


def test_snap_with_too_few_candidates_keeps_count():
    nov = np.ones(640)
    cand = np.array([0, 320])
    idx = select_novelty(nov, 8, alpha=1.0, candidates=cand)
    assert len(idx) == 8
    assert {0, 320}.issubset(set(idx))


def test_bad_alpha():
    with pytest.raises(ValueError):
        select_novelty(np.ones(10), 4, alpha=1.5)


def test_patch_masks_ratio_and_first_frame():
    rng = np.random.default_rng(1)
    change = rng.random((6, 14, 25))
    m = patch_masks(change, keep_ratio=0.4)
    assert m[0].all()
    for i in range(1, 6):
        assert m[i].sum() == round(0.4 * 14 * 25)
        # the kept tokens are the ones with the largest change
        assert change[i][m[i]].min() >= change[i][~m[i]].max()


def test_patch_masks_refresh():
    change = np.zeros((7, 4, 4))
    m = patch_masks(change, keep_ratio=0.25, refresh=3)
    assert m[0].all() and m[3].all() and m[6].all()
    assert m[1].sum() == 4


def test_patch_masks_bad_ratio():
    with pytest.raises(ValueError):
        patch_masks(np.zeros((2, 2, 2)), keep_ratio=0.0)


def test_shot_cuts_ignore_random_access_pictures():
    intra = np.zeros(300)
    irap = np.zeros(300, dtype=bool)
    intra[[0, 64, 128]] = 1.0
    irap[[0, 64, 128]] = True          # periodic random access pictures: no cut
    intra[[100, 103, 250]] = 0.97      # real cuts; 103 is merged into 100
    intra[180] = 0.6                   # strong motion, not a cut
    assert shot_cuts(intra, irap).tolist() == [100, 250]


def test_select_shots_one_frame_per_shot_first():
    idx = select_shots(300, np.array([100, 250]), 3)
    assert len(idx) == 3
    assert (idx < 100).sum() == 1 and ((idx >= 100) & (idx < 250)).sum() == 1 and (idx >= 250).sum() == 1


def test_select_shots_more_shots_than_frames_keeps_longest():
    idx = select_shots(300, np.array([10, 20, 200]), 2)
    # shots: [0,10) [10,20) [20,200) [200,300): the two longest get a frame
    assert len(idx) == 2
    assert 20 <= idx[0] < 200 and idx[1] >= 200


def test_select_shots_extra_frames_follow_length():
    idx = select_shots(1000, np.array([100]), 10)
    assert len(idx) == 10
    assert (idx < 100).sum() == 1 and (idx >= 100).sum() == 9


def test_select_shots_no_cuts_is_uniform():
    assert np.abs(select_shots(900, np.array([], dtype=int), 16) - select_uniform(900, 16)).max() <= 1


def test_select_shots_budget_larger_than_tiny_shots():
    idx = select_shots(20, np.array([2, 4]), 12)
    assert len(idx) == 12 and len(np.unique(idx)) == 12
    assert idx.min() >= 0 and idx.max() < 20


def test_select_shots_snaps_inside_the_shot():
    cand = np.array([0, 64, 128, 192, 256])
    idx = select_shots(300, np.array([100, 250]), 3, candidates=cand)
    # shot [250, 300) holds one candidate (256); shot [100, 250) holds 128 and 192
    assert idx.tolist() == [64, 192, 256] or idx.tolist() == [64, 128, 256]


def test_header_cuts():
    stype = np.zeros(300, dtype=int)
    irap = np.zeros(300, dtype=bool)
    stype[[0, 64, 128]] = 2
    irap[[0, 64, 128]] = True          # periodic random access pictures
    stype[[100, 104, 250]] = 2         # I pictures at scene cuts; 104 is merged into 100
    assert header_cuts(stype, irap).tolist() == [100, 250]
    assert header_cuts(np.ones(50, dtype=int), np.zeros(50, dtype=bool)).tolist() == []
