"""DeepSpeak v2: a small, unseen test subset taken straight from Hugging Face.

DeepSpeak (Barrington, Bohacek and Farid, 2024-2026; faridlab/deepspeak_v2 on Hugging Face) has
real webcam recordings of consenting people and fakes of four kinds: face swap, lip sync,
avatar (a whole talking head animated from one photo), plus AI voices (ElevenLabs, PlayHT,
Speechify) dubbed into some of them. We never train on it: it is a second test set next to
LAV-DF. Unlike LAV-DF it has whole-face swaps, so it is the first fair test of the video
module (trained on FaceForensics++ swaps) outside FF++.

The repo holds three annotation CSVs, the loader script ``deepspeak_v2.py`` and 25 zip files
of about 5 GB each (134 GB in all, more than our whole Drive). We do not download the zips.
A zip keeps its table of contents at the end, so we read that table and then only the bytes
of the clips we choose, over HTTP range requests (``huggingface_hub.HfFileSystem``).

Two steps (notebook Section 7):

``inspect``  downloads the small files, lists what is inside each zip (``zip_index.csv``) and
             prints the CSV columns and counts. Then a dry run of ``prepare`` prints the plan
             (how many clips of each kind, how many GB to download) without downloading.
``prepare``  downloads only the chosen clips, re-encodes every one of them the same way
             (first ``--max-seconds`` seconds, at most ``--max-height`` pixels high, H.264 +
             AAC), and saves ``deepspeak_subset.tar`` + ``manifest.csv`` to Drive. Each finished
             clip is also kept in Drive (``clips/``), so a restarted runtime does not start over.

Why re-encode: the dataset card warns that real and fake files may differ in how they were
encoded, which a detector can learn instead of the fake itself (the likely reason the video
module came out *reversed* on LAV-DF). Giving real and fake clips the same encoding removes
that shortcut, and short clips keep scoring time and memory reasonable on Colab.

``manifest.csv`` has the same columns as the LAV-DF one, so ``forensight.evaluation.score_lavdf``
scores it unchanged (``--root /content/deepspeak_subset --splits test``). Categories follow
LAV-DF: every DeepSpeak fake changes the face, so it is ``video_fake``, or ``both_fake`` if the
voice is AI-generated. ``details.csv`` adds the kind of fake, engine, face-swap variant and voice for each clip.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import subprocess
import tarfile
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from forensight import FAKE, REAL
from forensight.data.lavdf import COUNTS, MANIFEST, LavdfItem, check_archive, restore, sha256, write_manifest

REPO = "faridlab/deepspeak_v2"
ZIP_ROOT = f"datasets/{REPO}"
META_FILES = ("annotations-real.csv", "annotations-fake.csv", "annotations-split-def.csv", "deepspeak_v2.py")
ARCHIVE = "deepspeak_subset.tar"
DETAILS = "details.csv"
PLAN = "plan.csv"
KEEP = "clips"  # finished clips on Drive, so a restarted runtime does not start over
ZIP_INDEX = "zip_index.csv"
RESTORE_HINT = "Run 7b again (it redoes the DeepSpeak subset when the Drive copy is incomplete)."

FILE_COLS = ("video-file", "file", "filename", "file-name", "video", "video-path", "path", "name")
SPLIT_VALUES = {"train", "test", "dev", "val", "validation"}
REAL_AUDIO = {"", "real", "none", "original", "nan", "null", "false", "0"}
NO_SPEECH = {"no-speech", "nospeech", "no speech"}


def norm_key(k: str) -> str:
    return k.strip().lstrip("﻿").lower().replace("_", "-").replace(" ", "-")


def read_rows(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{norm_key(k): (v or "").strip() for k, v in r.items() if k is not None} for r in csv.DictReader(f)]


def find_file_column(rows: list[dict]) -> str:
    """The column holding the video file name: a known name, else the one whose values end in .mp4."""
    if not rows:
        raise ValueError("empty annotation file")
    keys = list(rows[0])
    for c in FILE_COLS:
        if c in keys:
            return c
    for k in keys:
        vals = [r[k] for r in rows[:200] if r[k]]
        if vals and sum(v.lower().endswith((".mp4", ".mov", ".webm", ".mkv")) for v in vals) >= 0.9 * len(vals):
            return k
    raise ValueError(f"no column with video file names among {keys}")


def first(row: dict, *names: str, default: str = "") -> str:
    for n in names:
        if row.get(n):
            return row[n]
    return default


def read_split_def(rows: list[dict]) -> tuple[str | None, dict[str, str]]:
    """``annotations-split-def.csv`` -> (key column, {key value: split}). (None, {}) if unreadable."""
    if not rows:
        return None, {}
    keys = list(rows[0])
    split_col = next((k for k in keys if {r[k].lower() for r in rows if r[k]} <= SPLIT_VALUES), None)
    if split_col is None:
        return None, {}
    key_col = next((k for k in keys if k != split_col), None)
    if key_col is None:
        return None, {}
    return key_col, {r[key_col]: r[split_col].lower() for r in rows if r[key_col]}


@dataclass(frozen=True)
class DsClip:
    source: str  # file name as written in the annotation CSV
    type: str  # "real" or "fake"
    kind: str  # "real", "face-swap", "lip-sync", "avatar", ...
    engine: str
    audio: str  # "real" or the voice engine (elevenlabs, playht, speechify)
    script: str
    split: str
    variant: str = ""  # face swap only: swapper model + face restorer (``gen-config``)
    member: str = ""  # path inside the zip
    zip: str = ""
    bytes: int = 0

    @property
    def audio_fake(self) -> bool:
        return self.type == "fake" and self.audio.lower() not in REAL_AUDIO

    @property
    def category(self) -> str:  # LAV-DF categories: every DeepSpeak fake changes the face
        if self.type == "real":
            return "real"
        return "both_fake" if self.audio_fake else "video_fake"

    @property
    def generator(self) -> str:
        return f"{self.engine}/{self.variant}" if self.variant else self.engine

    @property
    def group(self) -> str:
        if self.type == "real":
            return "real"
        return f"{self.kind or 'fake'} / {'AI voice' if self.audio_fake else 'real voice'}"


def _split_of(row: dict, key_col: str | None, split_map: dict[str, str]) -> str:
    """A clip belongs to a split only if every one of its keys (e.g. identity, or source and
    target identity for a fake) is in that split; otherwise "mixed" / "unknown"."""
    if not key_col or not split_map:
        return "all"
    vals = [row[k] for k in (key_col, f"{key_col}-source", f"{key_col}-target") if row.get(k)]
    splits = {split_map.get(v, "unknown") for v in vals}
    if not splits:
        return "unknown"
    return splits.pop() if len(splits) == 1 else "mixed"


def build_clips(real_rows: list[dict], fake_rows: list[dict], split_rows: list[dict]) -> list[DsClip]:
    key_col, split_map = read_split_def(split_rows)
    out = []
    for rows, typ in ((real_rows, "real"), (fake_rows, "fake")):
        if not rows:
            continue
        fcol = find_file_column(rows)
        for r in rows:
            if not r.get(fcol):
                continue
            out.append(DsClip(
                source=r[fcol], type=typ,
                kind="real" if typ == "real" else first(r, "kind", "type", "fake-type", default="fake").lower(),
                engine="" if typ == "real" else first(r, "engine", "generator", "method").lower(),
                audio="real" if typ == "real" else first(r, "audio-config", "audio", "audio-engine",
                                                         default="real").lower(),
                script=first(r, "script-type", "script").lower(),
                split=_split_of(r, key_col, split_map),
                variant="" if typ == "real" else first(r, "gen-config").lower(),
            ))
    return out


# ---------- matching CSV names to zip members ----------
def _parts(p: str) -> tuple[str, ...]:
    return tuple(x for x in PurePosixPath(p.replace("\\", "/")).parts if x not in ("", ".", "/"))


def attach_index(clips: list[DsClip], index_rows: list[dict]) -> tuple[list[DsClip], list[DsClip]]:
    """Find each clip's zip member: the member whose path ends with the CSV path (longest match)."""
    by_base: dict[str, list[dict]] = {}
    for r in index_rows:
        by_base.setdefault(_parts(r["member"])[-1], []).append(r)
    found, missing = [], []
    for c in clips:
        want = _parts(c.source)
        cands = by_base.get(want[-1], []) if want else []
        if len(cands) > 1:  # same file name in several folders: use the longest matching path ending
            def overlap(r, want=want):
                m, n = _parts(r["member"]), 0
                while n < min(len(m), len(want)) and m[-1 - n] == want[-1 - n]:
                    n += 1
                return n
            best = max(overlap(r) for r in cands)
            cands = [r for r in cands if overlap(r) == best]
        if len(cands) == 1:
            r = cands[0]
            found.append(replace(c, member=r["member"], zip=r["zip"], bytes=int(r["file-size"])))
        else:
            missing.append(c)
    return found, missing


# ---------- choosing the subset ----------
def select(clips: list[DsClip], n_real: int = 240, per_group: int = 120, split: str = "test",
           drop_no_speech: bool = True, seed: int = 42) -> list[DsClip]:
    """Balanced, deterministic choice from one split. Inside each group (real, or kind of fake x
    real/AI voice) the generators (and face-swap variants) take turns, so one big engine does
    not fill the group."""
    rng = random.Random(seed)
    pool = [c for c in clips if c.split == split or split == "any"]
    if drop_no_speech:  # audio and lip-sync need speech
        pool = [c for c in pool if c.script not in NO_SPEECH]
    groups: dict[str, dict[str, list[DsClip]]] = {}
    for c in sorted(pool, key=lambda c: c.source):
        groups.setdefault(c.group, {}).setdefault(c.generator, []).append(c)
    chosen = []
    for g in sorted(groups):
        n = n_real if g == "real" else per_group
        lists = [groups[g][e] for e in sorted(groups[g])]
        for lst in lists:
            rng.shuffle(lst)
        take, k = [], 0
        while len(take) < n and any(lists):
            lst = lists[k % len(lists)]
            if lst:
                take.append(lst.pop())
            k += 1
        chosen += take
    return sorted(chosen, key=lambda c: (c.group, c.source))


def fit_budget(pool: list[DsClip], chosen: list[DsClip], max_bytes: float, n_real: int, per_group: int,
               **select_kw) -> tuple[list[DsClip], float]:
    """Shrink every group by the same factor until the download fits ``max_bytes``."""
    total = sum(c.bytes for c in chosen)
    if total <= max_bytes or not chosen:
        return chosen, 1.0
    f = max_bytes / total
    while f > 0.05:
        sub = select(pool, n_real=int(n_real * f), per_group=int(per_group * f), **select_kw)
        if sum(c.bytes for c in sub) <= max_bytes:
            return sub, f
        f *= 0.9
    raise RuntimeError("cannot fit the download budget; raise --max-gb")


def table(clips: list[DsClip], col: str = "split") -> dict[str, dict[str, int]]:
    c = Counter((getattr(x, col), x.group) for x in clips)
    out: dict[str, dict[str, int]] = {}
    for (a, g), n in sorted(c.items()):
        out.setdefault(a, {})[g] = n
    return out


# ---------- remote zips ----------
def hf_fs(token: str | None):
    from huggingface_hub import HfFileSystem

    return HfFileSystem(token=token)


def list_zips(fs, root: str = ZIP_ROOT) -> list[str]:
    names = [p for p in fs.ls(root, detail=False) if p.endswith(".zip")]
    return sorted(names, key=lambda p: (len(p), p))


def index_zips(fs, zips: list[str], out_csv: str | Path, workers: int = 4) -> list[dict]:
    """List every member of every zip (reads only each zip's table of contents). Resumable."""
    out_csv = Path(out_csv)
    rows = read_rows(out_csv) if out_csv.exists() else []
    done = {r["zip"] for r in rows}
    todo = [z for z in zips if PurePosixPath(z).name not in done]

    def one(z):
        with fs.open(z, "rb", block_size=1 << 20) as f, zipfile.ZipFile(f) as zf:
            return [{"zip": PurePosixPath(z).name, "member": i.filename, "file-size": i.file_size,
                     "compress-size": i.compress_size} for i in zf.infolist() if not i.is_dir()]

    with ThreadPoolExecutor(workers) as ex:
        for z, got in zip(todo, ex.map(one, todo)):
            rows += [{k: str(v) for k, v in r.items()} for r in got]
            print(f"  indexed {PurePosixPath(z).name}: {len(got)} files", flush=True)
            _write_rows(out_csv, rows, ["zip", "member", "file-size", "compress-size"])
    return rows


def _write_rows(path: Path, rows: list[dict], cols: list[str]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def transcode(src: Path, dst: Path, max_seconds: float, max_height: int) -> None:
    """Same settings for every clip, real or fake (see the module notes)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = f"scale=-2:'min({max_height},ih)':flags=bicubic,fps=25"
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-t", str(max_seconds),
           "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-ar", "16000", "-ac", "1", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)


def duration_s(path: Path) -> float:
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                            "default=nw=1:nk=1", str(path)], capture_output=True, text=True, check=True)
        return round(float(r.stdout.strip()), 3)
    except Exception:
        return 0.0


def out_names(chosen: list[DsClip], name: str = "test") -> dict[DsClip, str]:
    """Short unique names inside the subset, e.g. ``test/<stem>.mp4`` (``name`` = its split name)."""
    names, used = {}, Counter()
    for c in chosen:
        stem = PurePosixPath(c.member or c.source).stem
        used[stem] += 1
        names[c] = f"{name}/{stem}{'' if used[stem] == 1 else f'_{used[stem]}'}.mp4"
    return names


def fetch_clips(fs, zip_root: str, chosen: list[DsClip], dest: Path, raw_dir: Path, *,
                keep_dir: Path | None = None, do_transcode: bool = True, max_seconds: float = 20.0,
                max_height: int = 720, workers: int = 3, tries: int = 3, name: str = "test") -> int:
    """Download only the chosen members (byte ranges), re-encode, keep the result.

    ``dest`` is on the fast local disk, which Colab wipes when the runtime restarts, so every
    finished clip is also copied to ``keep_dir`` (Drive). A re-run takes finished clips back from
    there and only downloads the rest."""
    names = out_names(chosen, name)
    by_zip: dict[str, list[DsClip]] = {}
    restored = 0
    for c in chosen:
        out = dest / names[c]
        if out.exists():
            continue
        kept = keep_dir / names[c] if keep_dir else None
        if kept is not None and kept.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(kept, out)
            restored += 1
        else:
            by_zip.setdefault(c.zip, []).append(c)
    left = sum(len(v) for v in by_zip.values())
    print(f"{len(chosen) - left} clips already done ({restored} taken back from Drive), {left} to download",
          flush=True)
    done, t0 = [0], time.time()

    def one_clip(zf: zipfile.ZipFile, z: str, c: DsClip) -> None:
        out = dest / names[c]
        raw = raw_dir / z / PurePosixPath(c.member).name
        raw.parent.mkdir(parents=True, exist_ok=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(c.member) as s, open(raw, "wb") as d:
            shutil.copyfileobj(s, d, 1 << 20)
        tmp = out.with_name(out.stem + ".part.mp4")
        if do_transcode:
            transcode(raw, tmp, max_seconds, max_height)
        else:
            shutil.copy2(raw, tmp)
        raw.unlink()
        if keep_dir is not None:  # Drive first: a clip counts as done only once it is safe there
            kept = keep_dir / names[c]
            kept.parent.mkdir(parents=True, exist_ok=True)
            part = kept.with_name(kept.stem + ".part.mp4")
            shutil.copy2(tmp, part)
            part.replace(kept)
        tmp.replace(out)

    def one_zip(z: str) -> int:
        n, f, zf = 0, None, None

        def close():
            for h in (zf, f):
                try:
                    if h is not None:
                        h.close()
                except Exception:
                    pass

        try:
            for c in by_zip[z]:
                for attempt in range(1, tries + 1):
                    try:
                        if zf is None:  # (re)open: a dropped connection leaves the old handle broken
                            f = fs.open(f"{zip_root}/{z}", "rb", block_size=8 << 20)
                            zf = zipfile.ZipFile(f)
                        one_clip(zf, z, c)
                        break
                    except Exception as e:
                        close()
                        f = zf = None
                        if attempt == tries:
                            raise
                        print(f"  retrying {names[c]} ({type(e).__name__}: {e})", flush=True)
                        time.sleep(5 * attempt)
                n += 1
                done[0] += 1
                k = done[0]
                if k % 10 == 0 or k == left:
                    rate = (time.time() - t0) / k
                    print(f"  {k}/{left} clips  {rate:.1f} s/clip  about {rate * (left - k) / 60:.0f} min left",
                          flush=True)
        finally:
            close()
        return n

    with ThreadPoolExecutor(workers) as ex:
        total = sum(ex.map(one_zip, sorted(by_zip)))
    return total


def to_items(chosen: list[DsClip], dest: Path, name: str = "test") -> list[LavdfItem]:
    names = out_names(chosen, name)
    return [LavdfItem(file=names[c], split=name, label=REAL if c.type == "real" else FAKE,
                      video_label=REAL if c.type == "real" else FAKE,
                      audio_label=FAKE if c.audio_fake else REAL, category=c.category,
                      duration=duration_s(dest / names[c])) for c in chosen]


def write_details(chosen: list[DsClip], path: Path, name: str = "test") -> None:
    names = out_names(chosen, name)
    rows = [{"file": names[c], "group": c.group, "kind": c.kind, "engine": c.engine, "variant": c.variant,
             "voice": c.audio,
             "script": c.script, "category": c.category, "source": c.source, "zip": c.zip,
             "member": c.member, "bytes": c.bytes} for c in chosen]
    _write_rows(path, rows, list(rows[0]) if rows else ["file"])


# ---------- the two commands ----------
def fetch_meta(token: str | None, meta_dir: Path) -> None:
    from huggingface_hub import hf_hub_download

    meta_dir.mkdir(parents=True, exist_ok=True)
    for name in META_FILES:
        if not (meta_dir / name).exists():
            # 403 / GatedRepoError here: this Hugging Face account has not been granted DeepSpeak v2
            hf_hub_download(REPO, name, repo_type="dataset", token=token, local_dir=str(meta_dir))


def load_meta(meta_dir: Path) -> list[DsClip]:
    real = read_rows(meta_dir / "annotations-real.csv")
    fake = read_rows(meta_dir / "annotations-fake.csv")
    split = read_rows(meta_dir / "annotations-split-def.csv")
    return build_clips(real, fake, split)


def describe(meta_dir: Path) -> None:
    """Print what the annotation files look like (paste this to Claude)."""
    for name in META_FILES[:3]:
        rows = read_rows(meta_dir / name)
        print(f"\n== {name}: {len(rows)} rows, columns: {list(rows[0]) if rows else []}")
        for r in rows[:2]:
            print("  ", json.dumps(r)[:400])
        for k in (rows[0] if rows else {}):
            vals = Counter(r[k] for r in rows)
            if 1 < len(vals) <= 12:
                print(f"   {k}: {dict(vals.most_common())}")


def plan(meta_dir: Path, *, n_real: int, per_group: int, split: str, max_gb: float, seed: int,
         drop_no_speech: bool = True) -> list[DsClip]:
    clips = load_meta(meta_dir)
    index = read_rows(meta_dir / ZIP_INDEX)
    found, missing = attach_index(clips, index)
    print(f"\n{len(clips)} clips in the CSVs, {len(found)} found in the zips, {len(missing)} not found")
    if missing:
        print("   not found, e.g.:", [m.source for m in missing[:3]])
    print("All clips by split and group:", json.dumps(table(found), indent=1))
    kw = {"split": split, "drop_no_speech": drop_no_speech, "seed": seed}
    chosen = select(found, n_real=n_real, per_group=per_group, **kw)
    chosen, f = fit_budget(found, chosen, max_gb * 1e9, n_real, per_group, **kw)
    if f < 1:
        print(f"Download budget {max_gb} GB: every group scaled to {f:.0%}")
    gb = sum(c.bytes for c in chosen) / 1e9
    print(f"Plan: {len(chosen)} clips from split '{split}', {gb:.1f} GB to download")
    for g, n in sorted(Counter(c.group for c in chosen).items()):
        eng = Counter(c.generator for c in chosen if c.group == g)
        print(f"   {g:28} {n:4}   {dict(eng) if g != 'real' else ''}")
    return chosen


def prepare(fs, zip_root: str, meta_dir: Path, out_dir: Path, work_dir: Path, *, dry_run: bool = False,
            do_transcode: bool = True, max_seconds: float = 20.0, max_height: int = 720, workers: int = 3,
            name: str = "test", **plan_kw) -> dict | None:
    """``name``: the split name written into the manifest and file paths. "test" for the test
    subset; "calib" for real clips from DeepSpeak's *train* identities used to calibrate (scored
    with all three modules, unlike LAV-DF's "train" split, which only gets lip-sync)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen = plan(meta_dir, **plan_kw)
    if plan_kw.get("split") == "train" and name == "test":
        raise ValueError("clips from DeepSpeak's train identities must not be named 'test'; use --name calib")
    write_details(chosen, out_dir / PLAN, name)
    if dry_run or not chosen:
        print(f"Dry run: nothing downloaded. The plan is in {out_dir / PLAN}")
        return None
    clips_dir = work_dir / "clips"
    fetch_clips(fs, zip_root, chosen, clips_dir, work_dir / "raw", keep_dir=out_dir / KEEP,
                do_transcode=do_transcode,
                max_seconds=max_seconds, max_height=max_height, workers=workers, name=name)
    items = to_items(chosen, clips_dir, name)
    write_manifest(items, clips_dir / MANIFEST)
    write_details(chosen, clips_dir / DETAILS, name)
    local_archive = work_dir / ARCHIVE
    with tarfile.open(local_archive, "w") as tf:  # mp4 is already compressed
        tf.add(clips_dir, arcname=".")
    for p in (local_archive, clips_dir / MANIFEST, clips_dir / DETAILS):
        shutil.copy2(p, out_dir / p.name)
    summary = {"subset": dict(Counter(c.group for c in chosen)),
               "categories": dict(Counter(i.category for i in items)), "n_subset": len(items),
               "transcoded": {"max_seconds": max_seconds, "max_height": max_height} if do_transcode else None,
               "archive_bytes": local_archive.stat().st_size, "archive_sha256": sha256(local_archive)}
    (out_dir / COUNTS).write_text(json.dumps(summary, indent=2), encoding="utf-8")  # last = complete
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Prepare the DeepSpeak v2 test subset used by ForenSight.")
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--meta", required=True, help="folder for the CSVs and zip_index.csv (Drive)")
    a = sub.add_parser("inspect", parents=[common])
    a.add_argument("--workers", type=int, default=4)
    b = sub.add_parser("prepare", parents=[common])
    b.add_argument("--out", required=True)
    b.add_argument("--work", default="/content/deepspeak_work")
    b.add_argument("--real", type=int, default=240, help="real clips")
    b.add_argument("--per-group", type=int, default=120, help="clips per kind of fake x real/AI voice")
    b.add_argument("--split", default="test", help="DeepSpeak split to take clips from: test, train or any")
    b.add_argument("--name", default="test", help="split name in the manifest ('calib' for train-split real clips)")
    b.add_argument("--max-gb", type=float, default=15.0, help="most to download (before re-encoding)")
    b.add_argument("--max-seconds", type=float, default=20.0)
    b.add_argument("--max-height", type=int, default=720)
    b.add_argument("--keep-original", action="store_true", help="no re-encoding (not recommended)")
    b.add_argument("--keep-no-speech", action="store_true")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--workers", type=int, default=3)
    b.add_argument("--dry-run", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("--archive", required=True)
    d = sub.add_parser("restore")
    d.add_argument("--archive", required=True)
    d.add_argument("--dest", default="/content/deepspeak_subset")
    args = p.parse_args(argv)

    if args.cmd == "check":
        problem = check_archive(args.archive)
        print(problem or "DeepSpeak subset archive is complete")
        raise SystemExit(1 if problem else 0)
    if args.cmd == "restore":
        items = restore(args.archive, args.dest, hint=RESTORE_HINT)
        print(f"{len(items)} clips ready in {args.dest}", json.dumps(dict(Counter(i.category for i in items))))
        return

    import os

    token = os.environ.get("HF_TOKEN")
    meta = Path(args.meta)
    fs = hf_fs(token)
    if args.cmd == "inspect":
        fetch_meta(token, meta)
        zips = list_zips(fs)
        print(f"{len(zips)} zip files in {REPO}; reading their tables of contents")
        index_zips(fs, zips, meta / ZIP_INDEX, workers=args.workers)
        describe(meta)
        return
    if not (meta / ZIP_INDEX).exists():
        raise SystemExit("run `inspect` first (7a)")
    s = prepare(fs, ZIP_ROOT, meta, Path(args.out), Path(args.work), dry_run=args.dry_run,
                do_transcode=not args.keep_original, max_seconds=args.max_seconds, max_height=args.max_height,
                workers=args.workers, name=args.name, n_real=args.real, per_group=args.per_group, split=args.split,
                max_gb=args.max_gb, seed=args.seed, drop_no_speech=not args.keep_no_speech)
    if s:
        print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
