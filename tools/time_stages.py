"""Time the stages of the pipeline on prepared streams, with nothing else running.

For every stream each stage runs ``--repeat`` times and the median is kept:
  nal_scan      list NAL units and picture sizes (no entropy decoding)
  parse_all     patched HM, parse only, all pictures
  parse_ref     patched HM, parse only, after dropping non reference pictures
  hm_full       unmodified HM, full decode
  ffmpeg_full   ffmpeg, full decode, one thread
  decode_all    PyAV, full decode (what uniform sampling needs)
  decode_key    PyAV, random access pictures only

usage: time_stages.py <work dir> <ref decoder> <patched decoder> key1 key2 ... [--repeat 3]
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cdvlm.frames import count_frames  # noqa: E402
from cdvlm.nal import drop_non_reference, list_nals, picture_sizes  # noqa: E402


def clock(fn, repeat):
    out = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


def main():
    args = sys.argv[1:]
    repeat = 3
    if "--repeat" in args:
        i = args.index("--repeat")
        repeat = int(args[i + 1])
        del args[i:i + 2]
    work, hm_ref, hm_cd, keys = args[0], args[1], args[2], args[3:]
    devnull = subprocess.DEVNULL
    for key in keys:
        bits = os.path.join(work, "enc", key + ".hevc")
        data = open(bits, "rb").read()
        fd, thin_path = tempfile.mkstemp(suffix=".hevc")
        os.close(fd)
        thin, kept, dropped = drop_non_reference(data)
        open(thin_path, "wb").write(thin)
        fd, stats_path = tempfile.mkstemp(suffix=".cds")
        os.close(fd)
        env = dict(os.environ, CD_STATS_FILE=stats_path, CD_BLOCK="16", CD_PARSE_ONLY="1")
        rec = {"key": key, "pictures": kept + dropped, "reference_pictures": kept, "bytes": len(data)}
        rec["nal_scan"] = clock(lambda: picture_sizes(list_nals(data)), repeat)
        rec["parse_all"] = clock(lambda: subprocess.run([hm_cd, "-b", bits, "-d", "0"], env=env, stdout=devnull, stderr=devnull, check=True), repeat)
        rec["parse_ref"] = clock(lambda: subprocess.run([hm_cd, "-b", thin_path, "-d", "0"], env=env, stdout=devnull, stderr=devnull, check=True), repeat)
        rec["hm_full"] = clock(lambda: subprocess.run([hm_ref, "-b", bits, "-d", "0"], stdout=devnull, stderr=devnull, check=True), repeat)
        rec["ffmpeg_full"] = clock(lambda: subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", bits, "-f", "null", "-"], stdout=devnull, stderr=devnull, check=True), repeat)
        rec["decode_all"] = clock(lambda: count_frames(bits), repeat)
        rec["decode_key"] = clock(lambda: count_frames(bits, keyframes_only=True), repeat)
        os.remove(thin_path)
        os.remove(stats_path)
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
