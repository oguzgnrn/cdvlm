"""Picture table from NAL unit and slice headers only (no entropy decoding).

Reads, for every coded picture: NAL unit type, slice type, picture order
count and size in bytes. Only the first bits of the SPS, the PPS and of each
first slice segment header are parsed (H.265, clauses 7.3.2.2, 7.3.2.3 and
7.3.6.1). This is the cheapest tier of the reader: it costs a scan of the byte
stream.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nal import Nal, list_nals

SPS, PPS = 33, 34
IDR_W_RADL, IDR_N_LP = 19, 20


class BitReader:
    """Reads bits from an RBSP (emulation prevention bytes already removed)."""

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def u(self, n: int) -> int:
        v = 0
        for _ in range(n):
            byte = self.data[self.pos >> 3]
            v = (v << 1) | ((byte >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return v

    def ue(self) -> int:
        zeros = 0
        while self.u(1) == 0:
            zeros += 1
            if zeros > 32:
                raise ValueError("bad Exp-Golomb code")
        return (1 << zeros) - 1 + (self.u(zeros) if zeros else 0)


def rbsp(payload: bytes) -> bytes:
    """Remove emulation prevention bytes (00 00 03 -> 00 00)."""
    out = bytearray()
    zeros = 0
    for b in payload:
        if zeros >= 2 and b == 3:
            zeros = 0
            continue
        out.append(b)
        zeros = zeros + 1 if b == 0 else 0
    return bytes(out)


def parse_sps(payload: bytes) -> dict:
    """SPS fields that the slice header needs. ``payload`` starts after the NAL unit header."""
    r = BitReader(rbsp(payload))
    r.u(4)                                   # sps_video_parameter_set_id
    max_sub_layers_minus1 = r.u(3)
    r.u(1)                                   # sps_temporal_id_nesting_flag
    r.u(96)                                  # general profile, tier and level
    present = [(r.u(1), r.u(1)) for _ in range(max_sub_layers_minus1)]
    if max_sub_layers_minus1 > 0:
        r.u(2 * (8 - max_sub_layers_minus1))
    for profile, level in present:
        if profile:
            r.u(88)
        if level:
            r.u(8)
    sps_id = r.ue()
    chroma_format_idc = r.ue()
    separate_colour_plane = r.u(1) if chroma_format_idc == 3 else 0
    width, height = r.ue(), r.ue()
    if r.u(1):                               # conformance_window_flag
        for _ in range(4):
            r.ue()
    r.ue()                                   # bit_depth_luma_minus8
    r.ue()                                   # bit_depth_chroma_minus8
    log2_max_poc_lsb = r.ue() + 4
    return {"id": sps_id, "width": width, "height": height, "separate_colour_plane": separate_colour_plane,
            "log2_max_poc_lsb": log2_max_poc_lsb}


def parse_pps(payload: bytes) -> dict:
    r = BitReader(rbsp(payload[:64]))
    pps_id, sps_id = r.ue(), r.ue()
    dependent = r.u(1)
    output_flag_present = r.u(1)
    extra_bits = r.u(3)
    return {"id": pps_id, "sps": sps_id, "dependent_slice_segments": dependent,
            "output_flag_present": output_flag_present, "num_extra_slice_header_bits": extra_bits}


def parse_first_slice(payload: bytes, nal_type: int, spss: dict, ppss: dict) -> tuple[int, int]:
    """(slice_type, pic_order_cnt_lsb) of a first slice segment; slice type 0 = B, 1 = P, 2 = I."""
    r = BitReader(rbsp(payload[:48]))
    if r.u(1) != 1:
        raise ValueError("not the first slice segment of a picture")
    if 16 <= nal_type <= 23:
        r.u(1)                               # no_output_of_prior_pics_flag
    pps = ppss[r.ue()]
    sps = spss[pps["sps"]]
    r.u(pps["num_extra_slice_header_bits"])
    slice_type = r.ue()
    if pps["output_flag_present"]:
        r.u(1)
    if sps["separate_colour_plane"]:
        r.u(2)
    lsb = 0 if nal_type in (IDR_W_RADL, IDR_N_LP) else r.u(sps["log2_max_poc_lsb"])
    return slice_type, lsb


@dataclass
class PictureTable:
    """One entry per picture, display order."""

    width: int
    height: int
    nal_unit_type: np.ndarray
    slice_type: np.ndarray   # 0 = B, 1 = P, 2 = I
    poc: np.ndarray
    decode_order: np.ndarray
    bytes: np.ndarray
    is_irap: np.ndarray

    @property
    def num_frames(self) -> int:
        return int(len(self.poc))


def picture_table(data: bytes, nals: list[Nal] | None = None) -> PictureTable:
    """Build the picture table of an Annex B byte stream."""
    nals = nals if nals is not None else list_nals(data)
    spss: dict[int, dict] = {}
    ppss: dict[int, dict] = {}
    pics = []  # [nal_type, slice_type, poc, bytes]
    prev_lsb = prev_msb = 0
    seen_irap = False
    for n in nals:
        body = data[n.header + 2:n.end]
        if n.type == SPS:
            s = parse_sps(body)
            spss[s["id"]] = s
        elif n.type == PPS:
            p = parse_pps(body)
            ppss[p["id"]] = p
        elif n.is_vcl:
            if not n.first_slice:
                if pics:
                    pics[-1][3] += n.size
                continue
            slice_type, lsb = parse_first_slice(body, n.type, spss, ppss)
            sps = spss[ppss[_pps_id(body, n.type)]["sps"]]
            max_lsb = 1 << sps["log2_max_poc_lsb"]
            irap = 16 <= n.type <= 23
            # picture order count, H.265 clause 8.3.1
            if irap and (n.type in (16, 17, 18, IDR_W_RADL, IDR_N_LP) or not seen_irap):
                msb = 0
            elif lsb < prev_lsb and prev_lsb - lsb >= max_lsb // 2:
                msb = prev_msb + max_lsb
            elif lsb > prev_lsb and lsb - prev_lsb > max_lsb // 2:
                msb = prev_msb - max_lsb
            else:
                msb = prev_msb
            seen_irap = seen_irap or irap
            poc = msb + lsb
            # the reference for the next picture: temporal layer 0, not RASL, RADL or a non reference picture
            if n.temporal_id == 0 and not (6 <= n.type <= 9) and not (n.type <= 14 and n.type % 2 == 0):
                prev_lsb, prev_msb = lsb, msb
            pics.append([n.type, slice_type, poc, n.size])
    if not pics:
        raise ValueError("no coded picture found")
    arr = np.asarray(pics, dtype=np.int64)
    nal_type, poc = arr[:, 0], arr[:, 2]
    # POC restarts at IDR pictures: build a key that keeps growing (same rule as reader.load_cds)
    base, top = 0, -1
    key = np.zeros(len(arr), dtype=np.int64)
    for i in range(len(arr)):
        if nal_type[i] in (IDR_W_RADL, IDR_N_LP) and i > 0:
            base = top + 1
        key[i] = base + poc[i]
        top = max(top, int(key[i]))
    order = np.argsort(key, kind="stable")
    sps0 = next(iter(spss.values()))
    return PictureTable(width=sps0["width"], height=sps0["height"], nal_unit_type=nal_type[order],
                        slice_type=arr[order, 1], poc=poc[order], decode_order=order.astype(np.int64),
                        bytes=arr[order, 3], is_irap=(nal_type[order] >= 16) & (nal_type[order] <= 23))


def _pps_id(body: bytes, nal_type: int) -> int:
    r = BitReader(rbsp(body[:16]))
    r.u(1)
    if 16 <= nal_type <= 23:
        r.u(1)
    return r.ue()
