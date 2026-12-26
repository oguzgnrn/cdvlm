import numpy as np
import pytest

from cdvlm.slicehdr import BitReader, parse_pps, parse_sps, picture_table, rbsp


class BitWriter:
    def __init__(self):
        self.bits = []

    def u(self, n, v):
        self.bits += [(v >> (n - 1 - i)) & 1 for i in range(n)]
        return self

    def ue(self, v):
        v += 1
        n = v.bit_length()
        self.bits += [0] * (n - 1)
        return self.u(n, v)

    def bytes(self):
        bits = self.bits + [1]                      # rbsp_stop_one_bit
        bits += [0] * (-len(bits) % 8)
        return bytes(int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8))


def escape(payload: bytes) -> bytes:
    """Insert emulation prevention bytes, as an encoder does."""
    out = bytearray()
    zeros = 0
    for b in payload:
        if zeros >= 2 and b <= 3:
            out.append(3)
            zeros = 0
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def nal(nal_type, payload, temporal_id=0):
    return b"\x00\x00\x00\x01" + bytes([(nal_type << 1) & 0x7E, temporal_id + 1]) + escape(payload)


def sps(width=800, height=448, log2_max_poc_lsb=8):
    w = BitWriter().u(4, 0).u(3, 0).u(1, 1)
    w.u(32, 0).u(32, 0).u(32, 0)                     # profile, tier, level: 96 bits
    w.ue(0).ue(1).ue(width).ue(height).u(1, 0).ue(0).ue(0).ue(log2_max_poc_lsb - 4)
    return nal(33, w.bytes())


def pps(extra_bits=0, output_flag=0):
    return nal(34, BitWriter().ue(0).ue(0).u(1, 0).u(1, output_flag).u(3, extra_bits).bytes())


def slice_nal(nal_type, slice_type, lsb, extra_bits=0, output_flag=0, lsb_bits=8, pad=5):
    w = BitWriter().u(1, 1)
    if 16 <= nal_type <= 23:
        w.u(1, 0)
    w.ue(0)
    w.u(extra_bits, 0) if extra_bits else None
    w.ue(slice_type)
    if output_flag:
        w.u(1, 1)
    if nal_type not in (19, 20):
        w.u(lsb_bits, lsb)
    return nal(nal_type, w.bytes() + b"\xaa" * pad)


def test_bit_reader_and_exp_golomb():
    w = BitWriter().u(3, 5).ue(0).ue(1).ue(7).ue(800)
    r = BitReader(w.bytes())
    assert (r.u(3), r.ue(), r.ue(), r.ue(), r.ue()) == (5, 0, 1, 7, 800)


def test_rbsp_removes_emulation_prevention():
    raw = b"\x12\x00\x00\x01\x00\x00\x00\x00\x03\x55"
    assert rbsp(escape(raw)) == raw
    assert b"\x00\x00\x01" not in escape(raw)


def test_parse_sps_and_pps():
    s = parse_sps(sps(800, 448, 8)[6:])
    assert (s["width"], s["height"], s["log2_max_poc_lsb"], s["separate_colour_plane"]) == (800, 448, 8, 0)
    p = parse_pps(pps(extra_bits=2, output_flag=1)[6:])
    assert (p["id"], p["sps"], p["num_extra_slice_header_bits"], p["output_flag_present"]) == (0, 0, 2, 1)


def test_picture_table_display_order_and_sizes():
    # decode order: IDR, P4, B2, b1, b3, CRA8 (b = non reference picture)
    stream = b"".join([
        sps(), pps(),
        slice_nal(20, 2, 0), slice_nal(1, 1, 4), slice_nal(1, 0, 2), slice_nal(0, 0, 1, pad=9),
        slice_nal(0, 0, 3), slice_nal(21, 2, 8),
    ])
    t = picture_table(stream)
    assert t.num_frames == 6 and (t.width, t.height) == (800, 448)
    assert t.poc.tolist() == [0, 1, 2, 3, 4, 8]
    assert t.decode_order.tolist() == [0, 3, 2, 4, 1, 5]
    assert t.slice_type.tolist() == [2, 0, 0, 0, 1, 2]
    assert t.is_irap.tolist() == [True, False, False, False, False, True]
    assert t.bytes[1] - t.bytes[3] == 4            # the picture with the longer payload


def test_poc_lsb_wraps_around():
    # 4 bit POC LSB: after 14 the value 2 means 18
    stream = b"".join([sps(log2_max_poc_lsb=4), pps(), slice_nal(20, 2, 0, lsb_bits=4)]
                      + [slice_nal(1, 1, v % 16, lsb_bits=4) for v in (4, 8, 12, 14, 18, 22)])
    assert picture_table(stream).poc.tolist() == [0, 4, 8, 12, 14, 18, 22]


def test_poc_restarts_at_idr():
    stream = b"".join([sps(), pps(), slice_nal(20, 2, 0), slice_nal(1, 1, 2), slice_nal(0, 0, 1),
                       slice_nal(20, 2, 0), slice_nal(1, 1, 2), slice_nal(0, 0, 1)])
    t = picture_table(stream)
    assert t.poc.tolist() == [0, 1, 2, 0, 1, 2]
    assert t.decode_order.tolist() == [0, 2, 1, 3, 5, 4]


def test_extra_header_bits_and_output_flag():
    stream = b"".join([sps(), pps(extra_bits=2, output_flag=1),
                       slice_nal(20, 2, 0, extra_bits=2, output_flag=1),
                       slice_nal(1, 1, 3, extra_bits=2, output_flag=1)])
    t = picture_table(stream)
    assert t.slice_type.tolist() == [2, 1] and t.poc.tolist() == [0, 3]


def test_no_picture():
    with pytest.raises(ValueError):
        picture_table(sps() + pps())
