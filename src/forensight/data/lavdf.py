"""LAV-DF: download layout, index and a balanced subset for fusion and testing.

LAV-DF (Cai et al., DICTA 2022 / CVIU 2023) comes from Hugging Face (ControlNet/LAV-DF) as
one file, ``LAV-DF.tar`` (25.6 GB, about 136k clips). Inside it:

    LAV-DF/metadata.json            (some copies also have metadata.min.json)
    LAV-DF/train/000001.mp4 ...
    LAV-DF/dev/...
    LAV-DF/test/...

Each metadata entry looks like::

    {"file": "test/000001.mp4", "split": "test", "modify_video": true, "modify_audio": false,
     "fake_periods": [[3.2, 3.6]], "duration": 7.4, "original": "test/000123.mp4", ...}

Fakes are *local*: only a short segment (often one replaced word) is changed, in the
video (lip-sync), the audio (cloned voice), or both. A clip is fake for the whole system if
either part is changed; ``video_label`` / ``audio_label`` say which part, so each module can be
judged on its own modality.

We do not need all 136k clips. ``prepare`` reads the tar twice without unpacking all of it
(pass 1: metadata, pass 2: only the chosen clips) and writes a small archive to Drive:

- ``train`` real clips only: to fit the SyncNet anomaly detector on real videos (Feng et al.,
  CVPR 2023), so it never sees a fake.
- ``dev``: balanced over the four categories, to fit and calibrate late fusion.
- ``test``: balanced over the four categories, for the final numbers.

Usage (Colab)::

    python -m forensight.data.lavdf prepare --tar /content/lavdf_dl/LAV-DF.tar \
        --out /content/drive/MyDrive/forensight/datasets/lavdf_subset
    python -m forensight.data.lavdf restore \
        --archive /content/drive/MyDrive/forensight/datasets/lavdf_subset/lavdf_subset.tar \
        --dest /content/lavdf_subset
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import tarfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from forensight import FAKE, REAL

CATEGORIES = ("real", "video_fake", "audio_fake", "both_fake")
SPLITS = ("train", "dev", "test")
MANIFEST = "manifest.csv"
ARCHIVE = "lavdf_subset.tar"
COUNTS = "counts.json"
_DONE = ".restore_complete"
_META_NAMES = ("metadata.min.json", "metadata.json")
_DROP_KEYS = ("timestamps", "transcript")  # large and not needed


@dataclass(frozen=True)
class LavdfItem:
    file: str  # relative to the dataset root, e.g. "test/000001.mp4"
    split: str
    label: int  # FAKE if video or audio was changed
    video_label: int
    audio_label: int
    category: str
    duration: float = 0.0
    original: str | None = None
    fake_periods: list = field(default_factory=list, hash=False, compare=False)


def category(modify_video: bool, modify_audio: bool) -> str:
    return CATEGORIES[int(bool(modify_video)) + 2 * int(bool(modify_audio))]


def item_from_meta(m: dict) -> LavdfItem:
    mv, ma = bool(m["modify_video"]), bool(m["modify_audio"])
    split = m.get("split") or m["file"].split("/", 1)[0]
    return LavdfItem(
        file=m["file"],
        split=split,
        label=FAKE if (mv or ma) else REAL,
        video_label=FAKE if mv else REAL,
        audio_label=FAKE if ma else REAL,
        category=category(mv, ma),
        duration=float(m.get("duration") or 0.0),
        original=m.get("original"),
        fake_periods=[list(p) for p in m.get("fake_periods") or []],
    )


def load_metadata(path: str | Path) -> list[LavdfItem]:
    with open(path, encoding="utf-8") as f:
        return [item_from_meta(m) for m in json.load(f)]


def counts(items: list[LavdfItem]) -> dict[str, dict[str, int]]:
    c = Counter((i.split, i.category) for i in items)
    return {s: {k: c[(s, k)] for k in CATEGORIES} for s in sorted({i.split for i in items})}


def select_subset(
    items: list[LavdfItem],
    dev_per_category: int = 300,
    test_per_category: int = 500,
    train_real: int = 1000,
    seed: int = 42,
) -> list[LavdfItem]:
    """Deterministic, balanced choice. Asks for more than exist just take all of them."""
    rng = random.Random(seed)
    by_key: dict[tuple[str, str], list[LavdfItem]] = {}
    for i in sorted(items, key=lambda x: x.file):
        by_key.setdefault((i.split, i.category), []).append(i)

    def take(split: str, cat: str, n: int) -> list[LavdfItem]:
        pool = list(by_key.get((split, cat), []))
        rng.shuffle(pool)
        return sorted(pool[:n], key=lambda x: x.file)

    chosen = take("train", "real", train_real)
    for split, n in (("dev", dev_per_category), ("test", test_per_category)):
        for cat in CATEGORIES:
            chosen += take(split, cat, n)
    return chosen


def write_manifest(items: list[LavdfItem], path: str | Path) -> None:
    cols = [f for f in LavdfItem.__dataclass_fields__ if f != "fake_periods"] + ["fake_periods"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i in items:
            row = asdict(i)
            row["fake_periods"] = json.dumps(row["fake_periods"])
            row["original"] = row["original"] or ""
            w.writerow(row)


def read_manifest(path: str | Path) -> list[LavdfItem]:
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append(LavdfItem(
                file=r["file"], split=r["split"], label=int(r["label"]),
                video_label=int(r["video_label"]), audio_label=int(r["audio_label"]),
                category=r["category"], duration=float(r["duration"] or 0),
                original=r["original"] or None, fake_periods=json.loads(r["fake_periods"] or "[]"),
            ))
    return out


# ---------- reading the big tar ----------
def _strip_root(name: str) -> tuple[str, str]:
    """'LAV-DF/test/000001.mp4' -> ('LAV-DF/', 'test/000001.mp4'); works without a top folder too."""
    parts = name.split("/")
    for k, p in enumerate(parts):
        if p in SPLITS or p in _META_NAMES:
            return "/".join(parts[:k]) + ("/" if k else ""), "/".join(parts[k:])
    return "", name


def extract_metadata(tar_path: str | Path, dest: str | Path) -> Path:
    """Pass 1: find the metadata file in the tar (stops early once found) and save a slim copy."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    found: dict[str, bytes] = {}
    with tarfile.open(tar_path, "r|*") as tf:
        for m in tf:
            base = m.name.rsplit("/", 1)[-1]
            if m.isfile() and base in _META_NAMES:
                found[base] = tf.extractfile(m).read()
                if "metadata.min.json" in found:
                    break
    if not found:
        raise FileNotFoundError(f"no metadata.json in {tar_path}")
    raw = found.get("metadata.min.json") or found["metadata.json"]
    meta = json.loads(raw)
    for m in meta:
        for k in _DROP_KEYS:
            m.pop(k, None)
    out = dest / "metadata.min.json"
    out.write_text(json.dumps(meta), encoding="utf-8")
    return out


def extract_files(tar_path: str | Path, files: list[str], dest: str | Path) -> int:
    """Pass 2: extract only the listed clips (paths relative to the dataset root) into dest."""
    dest = Path(dest)
    wanted = set(files)
    n = 0
    with tarfile.open(tar_path, "r|*") as tf:
        for m in tf:
            if not m.isfile():
                continue
            rel = _strip_root(m.name)[1]
            if rel in wanted:
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n += 1
                if n == len(wanted):
                    break
    return n


def prepare(tar_path: str | Path, out_dir: str | Path, work_dir: str | Path = "/content/lavdf_work",
            dev_per_category: int = 300, test_per_category: int = 500, train_real: int = 1000,
            seed: int = 42) -> dict:
    """Pick the subset from LAV-DF.tar and save ``lavdf_subset.tar`` + manifest + counts to out_dir."""
    out_dir, work = Path(out_dir), Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    meta_path = extract_metadata(tar_path, work)
    items = load_metadata(meta_path)
    full = counts(items)
    print("LAV-DF clips per split/category:", json.dumps(full))

    subset = select_subset(items, dev_per_category, test_per_category, train_real, seed)
    clips = work / "clips"
    n = extract_files(tar_path, [i.file for i in subset], clips)
    if n != len(subset):
        raise RuntimeError(f"found {n} of {len(subset)} chosen clips in the tar")
    write_manifest(subset, clips / MANIFEST)

    local_archive = work / ARCHIVE
    with tarfile.open(local_archive, "w") as tf:  # mp4 is already compressed
        tf.add(clips, arcname=".")
    shutil.copy2(local_archive, out_dir / ARCHIVE)
    shutil.copy2(clips / MANIFEST, out_dir / MANIFEST)
    shutil.copy2(meta_path, out_dir / "lavdf_metadata.min.json")
    summary = {"full": full, "subset": counts(subset), "seed": seed, "n_subset": len(subset),
               "archive_bytes": local_archive.stat().st_size, "archive_sha256": sha256(local_archive)}
    # written last: its presence means everything above was copied
    (out_dir / COUNTS).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def sha256(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def check_archive(archive: str | Path, full: bool = True) -> str | None:
    """None if the archive matches counts.json next to it, else the reason it does not.

    A Drive copy can be incomplete if the Colab runtime was closed or switched before
    Drive finished uploading it; such a file still opens as a tar but stops early.
    """
    archive = Path(archive)
    counts_path = archive.parent / COUNTS
    if not archive.exists():
        return f"{archive} not found"
    if not counts_path.exists():
        return f"{counts_path} not found"
    info = json.loads(counts_path.read_text(encoding="utf-8"))
    size, want = archive.stat().st_size, info.get("archive_bytes")
    if want is not None and size != want:
        return f"archive is {size / 1e6:.0f} MB but should be {want / 1e6:.0f} MB (incomplete copy)"
    if full and info.get("archive_sha256") and sha256(archive) != info["archive_sha256"]:
        return "archive checksum does not match counts.json (damaged or incomplete copy)"
    return None


def restore(archive: str | Path, dest: str | Path = "/content/lavdf_subset",
            hint: str = "Run 5a again (it redoes the LAV-DF subset when the Drive copy is incomplete).",
            ) -> list[LavdfItem]:
    """Unpack a subset archive from Drive to the fast local disk (skips if already fully done).

    Also used for the DeepSpeak subset, which is stored in the same layout."""
    dest = Path(dest)
    if not (dest / _DONE).exists():
        problem = check_archive(archive)
        if problem:
            raise RuntimeError(f"Subset archive is not usable: {problem}. {hint}")
        if dest.exists():  # leftovers from an interrupted restore
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        with tarfile.open(archive) as tf:
            if hasattr(tarfile, "data_filter"):  # Python 3.12+ (and patched 3.10/3.11): safe extraction
                tf.extractall(dest, filter="data")
            else:
                tf.extractall(dest)
    items = read_manifest(dest / MANIFEST)
    missing = [i.file for i in items if not (dest / i.file).exists()]
    if missing:
        (dest / _DONE).unlink(missing_ok=True)
        raise FileNotFoundError(f"{len(missing)} clips missing after restore, e.g. {missing[0]}")
    (dest / _DONE).write_text("ok", encoding="utf-8")
    return items


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Prepare the LAV-DF subset used by ForenSight.")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--tar", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--work", default="/content/lavdf_work")
    a.add_argument("--dev-per-category", type=int, default=300)
    a.add_argument("--test-per-category", type=int, default=500)
    a.add_argument("--train-real", type=int, default=1000)
    a.add_argument("--seed", type=int, default=42)
    b = sub.add_parser("restore")
    b.add_argument("--archive", required=True)
    b.add_argument("--dest", default="/content/lavdf_subset")
    c = sub.add_parser("check", help="exit 0 if the Drive archive is complete, 1 if not")
    c.add_argument("--archive", required=True)
    args = p.parse_args(argv)
    if args.cmd == "prepare":
        s = prepare(args.tar, args.out, args.work, args.dev_per_category, args.test_per_category,
                    args.train_real, args.seed)
        print(f"Subset: {s['n_subset']} clips, {s['archive_bytes'] / 1e6:.0f} MB")
        print(json.dumps(s["subset"], indent=2))
    elif args.cmd == "check":
        problem = check_archive(args.archive)
        print(problem or "LAV-DF subset archive is complete")
        raise SystemExit(1 if problem else 0)
    else:
        items = restore(args.archive, args.dest)
        print(f"{len(items)} clips ready in {args.dest}")
        print(json.dumps(counts(items), indent=2))


if __name__ == "__main__":
    main()
