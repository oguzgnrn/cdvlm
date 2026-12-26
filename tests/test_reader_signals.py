import numpy as np
import pytest

from cdvlm.reader import CH, CHANNELS, HEADER_DTYPE, load_cds, load_npz, save_npz
from cdvlm.selector import token_change
from cdvlm.signals import _fill_irap, _smooth, frame_signals, mini_gop, novelty, qstep, to_token_grid


def write_cds(path, pocs, nals, width=64, height=32, block=16, fill=None):
    """Write a statistics file the way the patched decoder does."""
    bw, bh = width // block, height // block
    ctu_w, ctu_h = -(-width // 64), -(-height // 64)
    rec = np.dtype([("h", HEADER_DTYPE), ("ctu_bits", "<i4", (ctu_h, ctu_w)),
                    ("grid", "<f4", (len(CHANNELS), bh, bw))])
    data = np.zeros(len(pocs), dtype=rec)
    for i, (poc, nal) in enumerate(zip(pocs, nals)):
        h = data["h"][i]
        h["magic"] = b"CDS1"
        h["header_bytes"] = HEADER_DTYPE.itemsize
        h["poc"] = poc
        h["decode_order"] = i
        h["slice_type"] = 2 if nal >= 16 else 1
        h["nal_unit_type"] = nal
        h["width"], h["height"], h["block"] = width, height, block
        h["bw"], h["bh"] = bw, bh
        h["ctu_size"], h["ctu_w"], h["ctu_h"] = 64, ctu_w, ctu_h
        h["num_channels"] = len(CHANNELS)
        data["h"][i] = h
        data["ctu_bits"][i] = 100 * (i + 1)
        data["grid"][i, CH["units"]] = 16.0
        data["grid"][i, CH["qp"]] = 16.0 * 28
        if fill:
            fill(i, data["grid"][i])
    data.tofile(path)


def test_header_size_matches_decoder():
    # 4 bytes magic + 17 ints + 2 ints + 32 ints, see PictureHeader in hm_patch/CdStats.cpp
    assert HEADER_DTYPE.itemsize == 4 + 4 * 17 + 4 * 2 + 4 * 32


def test_load_sorts_into_display_order(tmp_path):
    p = tmp_path / "a.cds"
    # decode order of a small B pyramid: I0 P4 B2 b1 b3
    write_cds(p, pocs=[0, 4, 2, 1, 3], nals=[19, 1, 1, 0, 0])
    cd = load_cds(str(p))
    assert list(cd.poc) == [0, 1, 2, 3, 4]
    assert list(cd.decode_order) == [0, 3, 2, 4, 1]
    assert cd.is_irap.tolist() == [True, False, False, False, False]
    assert cd.grid.shape == (5, len(CHANNELS), 2, 4)


def test_poc_reset_at_idr(tmp_path):
    p = tmp_path / "b.cds"
    # two closed GOPs; POC restarts at the second IDR
    write_cds(p, pocs=[0, 2, 1, 0, 2, 1], nals=[19, 1, 0, 19, 1, 0])
    cd = load_cds(str(p))
    assert list(cd.decode_order) == [0, 2, 1, 3, 5, 4]
    assert list(cd.poc) == [0, 1, 2, 0, 1, 2]


def test_bad_magic(tmp_path):
    p = tmp_path / "c.cds"
    p.write_bytes(b"XXXX" + bytes(HEADER_DTYPE.itemsize))
    with pytest.raises(ValueError):
        load_cds(str(p))


def test_npz_round_trip(tmp_path):
    p = tmp_path / "a.cds"
    write_cds(p, pocs=[0, 1, 2], nals=[19, 1, 1])
    cd = load_cds(str(p))
    save_npz(cd, str(tmp_path / "a.npz"))
    back = load_npz(str(tmp_path / "a.npz"))
    assert np.array_equal(back.grid, cd.grid)
    assert np.array_equal(back.ctu_bits, cd.ctu_bits)
    assert back.width == cd.width and back.block == cd.block


def test_qstep_doubles_every_six():
    assert qstep(4) == pytest.approx(1.0)
    assert qstep(28) / qstep(22) == pytest.approx(2.0)


def test_frame_signals_values(tmp_path):
    def fill(i, grid):
        if i == 1:
            grid[CH["skip"]] = 8.0      # half of every block skipped
            grid[CH["mvmag"]] = 16.0 * 2.0  # 2 samples per picture everywhere
            grid[CH["intra"], 0, 0] = 16.0  # one of eight blocks intra
    p = tmp_path / "d.cds"
    write_cds(p, pocs=[0, 1], nals=[19, 1], fill=fill)
    sig = frame_signals(load_cds(str(p)))
    assert sig.nonskip_ratio[1] == pytest.approx(0.5)
    assert sig.mv_mag[1] == pytest.approx(2.0)
    assert sig.intra_ratio[1] == pytest.approx(1 / 8)
    # 100 bits per CTU, one CTU, 64 x 32 luma samples
    assert sig.bits[0] == pytest.approx(100 / (64 * 32))


def test_fill_irap_uses_neighbours():
    x = np.array([1.0, 9.0, 3.0, 9.0])
    out = _fill_irap(x, np.array([False, True, False, True]))
    assert out.tolist() == [1.0, 2.0, 3.0, 3.0]


def test_novelty_in_unit_range(tmp_path):
    def fill(i, grid):
        grid[CH["mvmag"]] = 16.0 * i
    p = tmp_path / "e.cds"
    write_cds(p, pocs=list(range(6)), nals=[19, 1, 1, 1, 1, 1], fill=fill)
    nov = novelty(frame_signals(load_cds(str(p))))
    assert nov.min() >= 0.0 and nov.max() <= 1.0
    assert nov[5] > nov[1]


def test_token_grid_average():
    m = np.arange(2 * 2 * 4, dtype=float).reshape(2, 2, 4)
    t = to_token_grid(m, block=16, token=32, height=32, width=64)
    assert t.shape == (2, 1, 2)
    assert t[0, 0, 0] == pytest.approx(np.mean([0, 1, 4, 5]))


def test_token_grid_rejects_bad_ratio():
    with pytest.raises(ValueError):
        to_token_grid(np.zeros((1, 2, 2)), block=16, token=24, height=32, width=32)


def test_token_change_static_and_moving(tmp_path):
    def fill(i, grid):
        grid[CH["skip"]] = 16.0             # everything skipped, no motion
        if i == 2:
            grid[CH["skip"], :, 2:] = 0.0   # right half coded in picture 2
    p = tmp_path / "f.cds"
    write_cds(p, pocs=list(range(5)), nals=[19, 1, 1, 1, 1], fill=fill)
    cd = load_cds(str(p))
    ch = token_change(cd, kept=np.array([0, 4]), token=32)
    assert ch.shape == (2, 1, 2)
    assert (ch[0] == 1.0).all()            # first kept frame: everything new
    assert ch[1, 0, 0] == pytest.approx(0.0)  # left token never changed
    assert ch[1, 0, 1] == pytest.approx(1.0)  # right token changed in between


def test_mini_gop():
    # I b b b P b b b P ... : slice types 2 = I, 1 = P, 0 = B
    types = np.array([2] + [0, 0, 0, 1] * 5)
    assert mini_gop(types) == 4
    assert mini_gop(np.array([2, 1, 1, 1, 1])) == 1


def test_smooth_keeps_constant_and_mean():
    assert np.allclose(_smooth(np.full(20, 3.0), 5), 3.0)
    saw = np.tile([0.0, 0.0, 0.0, 0.0, 5.0], 8)
    out = _smooth(saw, 5)
    assert np.allclose(out[2:-2], 1.0)
