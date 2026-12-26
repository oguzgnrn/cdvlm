"""NAL unit level access to an HEVC Annex B byte stream.

Nothing is entropy decoded here. The module lists NAL units with their type
and size, and can write a thinner stream without the pictures that no other
picture refers to (sub-layer non-reference pictures). Such pictures can be
removed without any effect on the decoding of the rest (H.265, clause 7.4.2.2).
"""
from __future__ import annotations

from dataclasses import dataclass

NON_REFERENCE_TYPES = frozenset({0, 2, 4, 6, 8, 10, 12, 14})  # TRAIL_N, TSA_N, STSA_N, RADL_N, RASL_N, reserved
AUD, PREFIX_SEI, SUFFIX_SEI = 35, 39, 40


@dataclass
class Nal:
    start: int        # offset of the start code, including the leading zero byte of a 4 byte start code
    end: int          # offset where the next NAL unit starts, or the end of the data
    header: int       # offset of the two byte NAL unit header
    type: int         # nal_unit_type
    temporal_id: int
    first_slice: bool  # first_slice_segment_in_pic_flag (VCL units only)

    @property
    def is_vcl(self) -> bool:
        return self.type < 32

    @property
    def size(self) -> int:
        return self.end - self.start


def list_nals(data: bytes) -> list[Nal]:
    """All NAL units of an Annex B byte stream."""
    pos = []
    i = data.find(b"\x00\x00\x01")
    while i >= 0:
        pos.append(i)
        i = data.find(b"\x00\x00\x01", i + 3)
    # a start code may have a leading zero byte (00 00 00 01); that byte belongs to the unit it starts
    starts = [p - 1 if p > 0 and data[p - 1] == 0 else p for p in pos]
    out = []
    for k, p in enumerate(pos):
        end = starts[k + 1] if k + 1 < len(pos) else len(data)
        if p + 5 > len(data):
            break
        b0, b1 = data[p + 3], data[p + 4]
        t = (b0 >> 1) & 0x3F
        first = bool(data[p + 5] >> 7) if t < 32 and p + 5 < len(data) else False
        out.append(Nal(start=starts[k], end=end, header=p + 3, type=t, temporal_id=(b1 & 0x07) - 1,
                       first_slice=first))
    return out


def picture_sizes(nals: list[Nal]) -> list[tuple[int, int]]:
    """(nal_unit_type, bytes) of every coded picture, in decoding order."""
    pics: list[list[int]] = []
    for n in nals:
        if not n.is_vcl:
            continue
        if n.first_slice or not pics:
            pics.append([n.type, 0])
        pics[-1][1] += n.size
    return [(t, s) for t, s in pics]


def drop_non_reference(data: bytes) -> tuple[bytes, int, int]:
    """Remove the pictures that are not used for reference.

    Returns ``(thin stream, pictures kept, pictures dropped)``. SEI messages and
    access unit delimiters of a dropped picture are removed with it.
    """
    nals = list_nals(data)
    out = bytearray(data[:nals[0].start] if nals else data)
    pending: list[Nal] = []   # units that open an access unit, waiting for its first slice
    dropping = False
    kept = dropped = 0
    for n in nals:
        if n.is_vcl:
            if n.first_slice:
                dropping = n.type in NON_REFERENCE_TYPES
                if dropping:
                    dropped += 1
                else:
                    kept += 1
                    for p in pending:
                        out += data[p.start:p.end]
                pending = []
            if not dropping:
                out += data[n.start:n.end]
        elif n.type in (AUD, PREFIX_SEI):
            pending.append(n)
        elif n.type == SUFFIX_SEI:
            if not dropping:
                out += data[n.start:n.end]
        else:  # parameter sets, end of sequence and others are always kept
            for p in pending:
                out += data[p.start:p.end]
            pending = []
            out += data[n.start:n.end]
    return bytes(out), kept, dropped
