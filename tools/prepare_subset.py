"""Prepare a Video-MME subset: download, encode with x265, check with HM, read statistics.

Writes a manifest (JSON lines) for tools/run_eval.py. Every step is cached in
the work directory, so the script can be stopped and started again.

usage: prepare_subset.py --work DIR --short 40 --medium 0 [--qp 27] [--gop ra]
                         [--no-conformance] [--videos id1,id2,...]

The videos are taken at equal steps over the benchmark order, so all domains
are covered. Single videos are fetched from the archives on the Hugging Face
hub with HTTP range requests; the archives are not downloaded as a whole.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cdvlm.encode import check_conformance, encode_hevc, probe  # noqa: E402
from cdvlm.reader import read_bitstream, save_npz  # noqa: E402

BASE = "https://huggingface.co/datasets/lmms-lab/Video-MME/resolve/main/"
NUM_ARCHIVES = 20
PACKAGED_INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cdvlm", "data", "videomme_archive_index.json")


def load_meta(work: str):
    import pandas as pd
    import requests

    path = os.path.join(work, "videomme_test.parquet")
    if not os.path.exists(path):
        r = requests.get(BASE + "videomme/test-00000-of-00001.parquet", timeout=300)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    return pd.read_parquet(path)


def _retry(fn, what: str, tries: int = 7):
    """Call ``fn``; on a remote error (rate limit, network) wait and try again."""
    delay = 10
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001  remote errors come in many types
            if attempt == tries - 1:
                raise
            print(f"{what}: {str(exc)[:120]}; next try in {delay} s", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 300)


def _remote_zip(name: str):
    """Open one benchmark archive for range requests. ``HF_TOKEN`` is used if it is set."""
    from remotezip import RemoteZip

    token = os.environ.get("HF_TOKEN")
    kwargs = {"headers": {"Authorization": f"Bearer {token}"}} if token else {}
    return _retry(lambda: RemoteZip(BASE + name, **kwargs), f"open {name}")


def archive_index(work: str) -> dict:
    """Map videoID -> (archive, member name, bytes) for all archives.

    The index shipped with the package is used when it exists, so a normal run
    sends no index requests. Otherwise the index is built once and cached.
    """
    path = os.path.join(work, "archive_index.json")
    for p in (path, PACKAGED_INDEX):
        if os.path.exists(p):
            return json.load(open(p))
    part = path + ".part"
    index, done = {}, []
    if os.path.exists(part):
        saved = json.load(open(part))
        index, done = saved["index"], saved["done"]
    for k in range(1, NUM_ARCHIVES + 1):
        name = f"videos_chunked_{k:02d}.zip"
        if name in done:
            continue
        with _remote_zip(name) as z:
            for info in z.infolist():
                if info.filename.endswith(".mp4"):
                    vid = os.path.splitext(os.path.basename(info.filename))[0]
                    index[vid] = [name, info.filename, info.file_size]
        done.append(name)
        json.dump({"index": index, "done": done}, open(part, "w"))
        print(f"indexed {name}: {len(index)} videos so far", flush=True)
    json.dump(index, open(path, "w"))
    return index


def pick_videos(meta, duration: str, n: int) -> list[str]:
    """``n`` videos of one duration class at equal steps over the benchmark order."""
    ids = list(meta[meta.duration == duration].drop_duplicates("videoID").sort_values("video_id").videoID)
    if n <= 0:
        return []
    n = min(n, len(ids))
    step = len(ids) / n
    return [ids[int(i * step)] for i in range(n)]


def download(videos: list[str], index: dict, src_dir: str):
    by_archive: dict[str, list[str]] = {}
    for v in videos:
        if not os.path.exists(os.path.join(src_dir, v + ".mp4")):
            by_archive.setdefault(index[v][0], []).append(v)

    def fetch(archive: str, vids: list[str]):
        with _remote_zip(archive) as z:
            for v in vids:
                final = os.path.join(src_dir, v + ".mp4")
                if os.path.exists(final):
                    continue  # done in an earlier try
                tmp = os.path.join(src_dir, v + ".part")
                with z.open(index[v][1]) as src, open(tmp, "wb") as out:
                    while True:
                        buf = src.read(1 << 20)
                        if not buf:
                            break
                        out.write(buf)
                os.replace(tmp, final)
                print(f"downloaded {v} ({index[v][2] / 1e6:.1f} MB)", flush=True)

    for archive, vids in sorted(by_archive.items()):
        _retry(lambda a=archive, vs=vids: fetch(a, vs), f"download from {archive}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--short", type=int, default=40)
    ap.add_argument("--medium", type=int, default=0)
    ap.add_argument("--videos", default="", help="explicit videoID list, overrides --short/--medium")
    ap.add_argument("--qp", type=int, default=27)
    ap.add_argument("--gop", default="ra")
    ap.add_argument("--hm-ref", default=None)
    ap.add_argument("--hm-cd", default=None)
    ap.add_argument("--no-conformance", action="store_true")
    args = ap.parse_args()

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    hm_ref = args.hm_ref or os.path.join(root, "third_party", "HM", "bin", "TAppDecoderStatic")
    hm_cd = args.hm_cd or os.path.join(root, "third_party", "HM-cd", "bin", "TAppDecoderStatic")
    src_dir, enc_dir, st_dir = (os.path.join(args.work, d) for d in ("videomme", "enc", "stats"))
    for d in (src_dir, enc_dir, st_dir):
        os.makedirs(d, exist_ok=True)

    meta = load_meta(args.work)
    if args.videos:
        videos = [v for v in args.videos.split(",") if v]
    else:
        videos = pick_videos(meta, "short", args.short) + pick_videos(meta, "medium", args.medium)
    index = archive_index(args.work)
    download(videos, index, src_dir)

    tag = f"{args.gop}_qp{args.qp}"
    manifest_path = os.path.join(args.work, f"manifest_{tag}.jsonl")
    log_path = os.path.join(args.work, f"prepare_{tag}.jsonl")
    done = {}
    if os.path.exists(log_path):
        for line in open(log_path):
            r = json.loads(line)
            done[r["video"]] = r
    with open(log_path, "a") as log:
        for i, v in enumerate(videos):
            if v in done:
                continue
            src = os.path.join(src_dir, v + ".mp4")
            bits = os.path.join(enc_dir, f"{v}_{tag}.hevc")
            stats = os.path.join(st_dir, f"{v}_{tag}.npz")
            info = probe(src)
            rec = {"video": v, "bitstream": bits, "stats": stats, "fps": info["fps"]}
            if not os.path.exists(bits):
                enc = encode_hevc(src, bits, qp=args.qp, gop=args.gop)
                rec.update(encode_s=enc.seconds, width=enc.width, height=enc.height)
            rec["bytes"] = os.path.getsize(bits)
            if not args.no_conformance:
                conf = check_conformance(bits, hm_ref)
                rec.update({"ref_" + k: val for k, val in conf.items()})
            cd, seconds = read_bitstream(bits, hm_cd, block=16, parse_only=True)
            save_npz(cd, stats)
            rec.update(parse_s=seconds, frames=cd.num_frames)
            done[v] = rec
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"[{i + 1}/{len(videos)}] {v}: {cd.num_frames} frames, parse {seconds:.1f} s", flush=True)

    with open(manifest_path, "w") as f:
        for v in videos:
            rec = dict(done[v])
            rows = meta[meta.videoID == v]
            rec["questions"] = [
                {"question_id": r.question_id, "question": r.question, "options": list(r.options),
                 "answer": r.answer, "duration": r.duration, "task_type": r.task_type, "domain": r.domain}
                for r in rows.itertuples()]
            f.write(json.dumps(rec) + "\n")
    print("manifest:", manifest_path, "videos:", len(videos), "questions:", sum(len(meta[meta.videoID == v]) for v in videos))


if __name__ == "__main__":
    main()
