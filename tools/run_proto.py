"""Feasibility batch: encode, check conformance, read compressed domain statistics.

For every (video, GOP structure, QP) job this script
  1. encodes the source with x265,
  2. decodes the stream with the unmodified HM decoder and counts picture hash matches,
  3. runs the patched HM decoder in parse only mode and stores the statistics,
  4. optionally runs the patched decoder with full reconstruction and compares the statistics,
  5. times a full decode with ffmpeg (one thread).
One JSON line per job is appended to the log, so the run can be resumed.

usage: run_proto.py <source dir> <work dir> <ref decoder> <patched decoder> <jobs.json>
"""
from __future__ import annotations

import filecmp
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cdvlm.encode import check_conformance, encode_hevc  # noqa: E402
from cdvlm.reader import load_cds  # noqa: E402


def timed(cmd, env=None):
    e = dict(os.environ)
    e.update(env or {})
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=e, capture_output=True, text=True)
    return time.perf_counter() - t0, p


def main():
    src_dir, work, hm_ref, hm_cd, jobs_path = sys.argv[1:6]
    enc_dir, st_dir = os.path.join(work, "enc"), os.path.join(work, "stats")
    os.makedirs(enc_dir, exist_ok=True)
    os.makedirs(st_dir, exist_ok=True)
    log_path = os.path.join(work, "proto_log.jsonl")
    done = set()
    if os.path.exists(log_path):
        for line in open(log_path):
            done.add(json.loads(line)["key"])
    jobs = json.load(open(jobs_path))
    for job in jobs:
        vid, gop, qp = job["video"], job["gop"], int(job["qp"])
        key = f"{vid}_{gop}_qp{qp}"
        if key in done:
            continue
        rec = {"key": key, "video": vid, "gop": gop, "qp": qp}
        bits = os.path.join(enc_dir, key + ".hevc")
        if not os.path.exists(bits):
            r = encode_hevc(os.path.join(src_dir, vid + ".mp4"), bits, qp=qp, gop=gop)
            rec.update(encode_s=r.seconds, width=r.width, height=r.height)
        rec["bytes"] = os.path.getsize(bits)
        conf = check_conformance(bits, hm_ref)
        rec.update({"ref_" + k: v for k, v in conf.items()})
        raw = os.path.join(st_dir, key + ".cds")
        dt, p = timed([hm_cd, "-b", bits, "-d", "0"],
                      {"CD_STATS_FILE": raw, "CD_BLOCK": "16", "CD_PARSE_ONLY": "1"})
        rec.update(parse_s=dt, parse_rc=p.returncode)
        if job.get("compare_full"):
            raw_full = os.path.join(st_dir, key + ".full.cds")
            dt, p = timed([hm_cd, "-b", bits, "-d", "0"], {"CD_STATS_FILE": raw_full, "CD_BLOCK": "16"})
            rec.update(full_stats_s=dt, full_hash_ok=p.stdout.count("(OK)"),
                       stats_identical=filecmp.cmp(raw, raw_full, shallow=False))
            os.remove(raw_full)
        dt, p = timed(["ffmpeg", "-v", "error", "-threads", "1", "-i", bits, "-f", "null", "-"])
        rec.update(ffmpeg1_s=dt)
        cd = load_cds(raw)
        np.savez_compressed(
            os.path.join(st_dir, key + ".npz"), width=cd.width, height=cd.height, block=cd.block,
            poc=cd.poc, decode_order=cd.decode_order, slice_type=cd.slice_type, temporal_id=cd.temporal_id,
            slice_qp=cd.slice_qp, nal_unit_type=cd.nal_unit_type, is_irap=cd.is_irap,
            ctu_bits=cd.ctu_bits, grid=cd.grid, ref_poc=cd.ref_poc, num_ref=cd.num_ref)
        os.remove(raw)
        rec["frames"] = cd.num_frames
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
