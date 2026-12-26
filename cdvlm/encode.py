"""Transcode a source video to an HEVC elementary stream with x265 (through ffmpeg).

The encoder is only configured, never modified, so every stream stays a
standard H.265 bitstream. A decoded picture hash SEI (MD5) is written so that
any conforming decoder can verify each picture.
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass

# GOP structures. "ra" is a random access structure with a B pyramid, "ld" is low delay P.
GOP_PARAMS = {
    "ra": "keyint=64:min-keyint=64:bframes=4:b-pyramid=1",
    "ld": "keyint=64:min-keyint=64:bframes=0",
}


@dataclass
class EncodeResult:
    path: str
    width: int
    height: int
    seconds: float
    bytes: int


def probe(path: str) -> dict:
    """Width, height, frame rate and duration of the first video stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames,duration", "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = (int(v) for v in s["r_frame_rate"].split("/"))
    return {"width": int(s["width"]), "height": int(s["height"]), "fps": num / den,
            "frames": int(s.get("nb_frames") or 0), "duration": float(s.get("duration") or 0.0)}


def target_size(width: int, height: int, short_side: int = 448, multiple: int = 32) -> tuple[int, int]:
    """Scale so that the short side is ``short_side``; round both sides to ``multiple``.

    With ``multiple`` equal to the token size of the model the HEVC block grid
    and the token grid line up (one 64x64 CTU covers 2x2 tokens of 32 samples).
    """
    scale = short_side / min(width, height)
    w = max(multiple, int(round(width * scale / multiple)) * multiple)
    h = max(multiple, int(round(height * scale / multiple)) * multiple)
    return w, h


def encode_hevc(src: str, dst: str, qp: int, gop: str = "ra", short_side: int = 448,
                multiple: int = 32, preset: str = "medium") -> EncodeResult:
    """Encode ``src`` to a raw HEVC stream ``dst`` (Annex B) at a fixed QP."""
    if gop not in GOP_PARAMS:
        raise ValueError(f"unknown GOP structure {gop!r}")
    info = probe(src)
    w, h = target_size(info["width"], info["height"], short_side, multiple)
    params = f"qp={qp}:{GOP_PARAMS[gop]}:hash=1:info=0:log-level=error"
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", src, "-an", "-vf", f"scale={w}:{h}:flags=bicubic",
           "-pix_fmt", "yuv420p", "-c:v", "libx265", "-preset", preset, "-x265-params", params,
           "-f", "hevc", dst]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"encode failed: {proc.stderr[-500:]}")
    import os
    return EncodeResult(path=dst, width=w, height=h, seconds=seconds, bytes=os.path.getsize(dst))


def check_conformance(bitstream: str, reference_decoder: str) -> dict:
    """Decode with an unmodified HM decoder and count the picture hash results.

    Returns the number of pictures, the number of hashes that matched and the
    number that did not, plus the decode time.
    """
    t0 = time.perf_counter()
    proc = subprocess.run([reference_decoder, "-b", bitstream, "-d", "0"], capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    out = proc.stdout
    pictures = sum(1 for line in out.splitlines() if line.startswith("POC"))
    return {"returncode": proc.returncode, "pictures": pictures, "hash_ok": out.count("(OK)"),
            "hash_error": out.count("***ERROR***"), "hash_unknown": out.count("(unk)"), "seconds": seconds}
