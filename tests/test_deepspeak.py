import csv
import shutil
import subprocess
import zipfile

import pytest

from forensight import FAKE, REAL
from forensight.data import deepspeak as ds
from forensight.data import lavdf


def _csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class LocalFS:
    """The two methods of huggingface_hub.HfFileSystem the code uses, on local files."""

    def ls(self, root, detail=False):
        from pathlib import Path

        return sorted(str(p) for p in Path(root).iterdir())

    def open(self, path, mode="rb", block_size=None):
        return open(path, mode)


class CountingFS(LocalFS):
    opens = 0

    def open(self, path, mode="rb", block_size=None):
        if str(path).endswith(".zip"):
            CountingFS.opens = self.opens = self.opens + 1
        return super().open(path, mode)


class FlakyFS(LocalFS):
    """The first zip handle breaks after it is opened, like a dropped HTTP connection."""

    failed = False

    def open(self, path, mode="rb", block_size=None):
        f = super().open(path, mode)
        if not self.failed and str(path).endswith(".zip"):
            self.failed = True
            f.close()
        return f


def _dataset(tmp_path, n=8):
    """A tiny DeepSpeak look-alike: 2 identities per split, 2 zips, real + 3 kinds of fake."""
    meta = tmp_path / "meta"
    meta.mkdir()
    split = {"1": "train", "2": "train", "3": "test", "4": "test"}
    _csv(meta / "annotations-split-def.csv", [{"identity": k, "split": v} for k, v in split.items()])
    real, fake, files = [], [], []
    for i in range(n):
        ident = str(1 + i % 4)
        real.append({"video_file": f"real/{i:03d}.mp4", "identity": ident,
                     "script_type": "no-speech" if i == 0 else "scripted-short"})
        files.append(f"real/{i:03d}.mp4")
        for kind, engine, audio in (("face-swap", "facefusion", "real"), ("lip-sync", "latentsync", "elevenlabs"),
                                    ("lip-sync", "diff2lip", "real"), ("avatar", "memo", "playht")):
            name = f"fake/{kind}_{engine}_{audio}_{i:03d}.mp4"
            fake.append({"video_file": name, "kind": kind, "engine": engine, "audio_config": audio,
                         "identity_source": str(1 + (i + 1) % 4 if i % 2 else ident), "identity_target": ident,
                         "script_type": "scripted-long"})
            files.append(name)
    _csv(meta / "annotations-real.csv", real)
    _csv(meta / "annotations-fake.csv", fake)
    zips = tmp_path / "hub"
    zips.mkdir()
    for z in range(2):
        with zipfile.ZipFile(zips / f"deepspeak-v2-{z}.zip", "w") as zf:
            for f in files[z::2]:
                zf.writestr(f"deepspeak_v2/{f}", f.encode())  # content = its own name
    return meta, zips


def test_columns_are_normalised_and_categories_follow_lavdf(tmp_path):
    meta, _ = _dataset(tmp_path)
    clips = ds.load_meta(meta)
    assert len(clips) == 8 * 5
    by = {c.source: c for c in clips}
    assert by["real/003.mp4"].category == "real" and by["real/003.mp4"].split == "test"
    assert by["real/001.mp4"].split == "train"
    fs = by["fake/face-swap_facefusion_real_003.mp4"]
    assert (fs.category, fs.group) == ("video_fake", "face-swap / real voice")
    ls = by["fake/lip-sync_latentsync_elevenlabs_002.mp4"]
    assert (ls.category, ls.group, ls.audio_fake) == ("both_fake", "lip-sync / AI voice", True)
    # identities 3 (test) and 1 (train): the clip belongs to neither split
    assert by["fake/avatar_memo_playht_003.mp4"].split == "mixed"


def test_file_column_found_by_content():
    rows = [{"clip": f"x/{i}.mp4", "n": "1"} for i in range(5)]
    assert ds.find_file_column(rows) == "clip"
    with pytest.raises(ValueError):
        ds.find_file_column([{"a": "1"}])


def test_index_and_attach(tmp_path):
    meta, zips = _dataset(tmp_path)
    fs = LocalFS()
    rows = ds.index_zips(fs, ds.list_zips(fs, str(zips)), meta / ds.ZIP_INDEX, workers=2)
    assert len(rows) == 40 and {r["zip"] for r in rows} == {"deepspeak-v2-0.zip", "deepspeak-v2-1.zip"}
    again = ds.index_zips(fs, ds.list_zips(fs, str(zips)), meta / ds.ZIP_INDEX)  # resumes: nothing new
    assert len(again) == 40
    found, missing = ds.attach_index(ds.load_meta(meta), ds.read_rows(meta / ds.ZIP_INDEX))
    assert not missing and all(c.member.startswith("deepspeak_v2/") and c.bytes > 0 for c in found)


def test_select_balances_groups_rotates_engines_and_drops_no_speech(tmp_path):
    meta, _ = _dataset(tmp_path, n=40)
    clips = ds.load_meta(meta)
    a = ds.select(clips, n_real=6, per_group=4, seed=3)
    assert a == ds.select(clips, n_real=6, per_group=4, seed=3)
    groups = {c.group for c in a}
    assert all(c.split == "test" for c in a)
    assert sum(c.group == "real" for c in a) == 6
    assert all(sum(c.group == g for c in a) <= 4 for g in groups - {"real"})
    lip_real = [c for c in a if c.group == "lip-sync / real voice"]
    assert {c.engine for c in lip_real} == {"diff2lip"}
    assert not any(c.script in ds.NO_SPEECH for c in a)
    two_engines = [ds.DsClip(f"f{i}.mp4", "fake", "lip-sync", e, "real", "", "test")
                   for i, e in enumerate(["a"] * 10 + ["b"] * 2)]
    pick = ds.select(two_engines, n_real=0, per_group=4)
    assert sorted(c.engine for c in pick) == ["a", "a", "b", "b"]  # small engine not crowded out


def test_face_swap_variants_take_turns():
    clips = [ds.DsClip(f"s{i}.mp4", "fake", "face-swap", "facefusion", "real", "", "test", variant=v)
             for i, v in enumerate(["simswap"] * 20 + ["inswapper"] * 3)]
    pick = ds.select(clips, n_real=0, per_group=6)
    assert sorted(c.variant for c in pick) == ["inswapper"] * 3 + ["simswap"] * 3
    assert pick[0].generator in {"facefusion/simswap", "facefusion/inswapper"}


def test_budget_shrinks_every_group(tmp_path):
    clips = [ds.DsClip(f"{g}{i}.mp4", "real" if g == "r" else "fake", "real" if g == "r" else "face-swap",
                       "", "real", "", "test", member=f"{g}{i}.mp4", zip="z", bytes=100)
             for g in "rf" for i in range(50)]
    chosen = ds.select(clips, n_real=20, per_group=20)
    small, f = ds.fit_budget(clips, chosen, 2000, 20, 20, split="test")
    assert f < 1 and sum(c.bytes for c in small) <= 2000
    assert sum(c.type == "real" for c in small) == sum(c.type == "fake" for c in small)


def test_prepare_restore_and_score_manifest(tmp_path):
    meta, zips = _dataset(tmp_path, n=12)
    fs = LocalFS()
    ds.index_zips(fs, ds.list_zips(fs, str(zips)), meta / ds.ZIP_INDEX)
    out, work = tmp_path / "drive", tmp_path / "work"
    kw = {"n_real": 3, "per_group": 2, "split": "test", "max_gb": 1.0, "seed": 0}
    assert ds.prepare(fs, str(zips), meta, out, work, dry_run=True, **kw) is None
    assert (out / ds.PLAN).exists() and not (out / ds.ARCHIVE).exists()
    s = ds.prepare(fs, str(zips), meta, out, work, do_transcode=False, workers=2, **kw)
    assert s["n_subset"] == 3 + 2 * 4
    assert lavdf.check_archive(out / ds.ARCHIVE) is None
    items = lavdf.restore(out / ds.ARCHIVE, tmp_path / "local", hint=ds.RESTORE_HINT)
    assert len(items) == s["n_subset"] and {i.split for i in items} == {"test"}
    for i in items:
        body = (tmp_path / "local" / i.file).read_bytes().decode()
        assert body.startswith("real/" if i.label == REAL else "fake/")
        assert (i.video_label == FAKE) == (i.label == FAKE)
        assert (i.audio_label == FAKE) == (i.category == "both_fake")
    assert len(list((out / ds.KEEP).rglob("*.mp4"))) == s["n_subset"]  # every clip also kept on Drive
    # a second run reuses what is already on the local disk
    assert ds.fetch_clips(fs, str(zips), [], work / "clips", work / "raw") == 0


def test_restarted_runtime_takes_finished_clips_back_from_drive(tmp_path):
    meta, zips = _dataset(tmp_path, n=12)
    fs = CountingFS()
    ds.index_zips(fs, ds.list_zips(fs, str(zips)), meta / ds.ZIP_INDEX)
    found, _ = ds.attach_index(ds.load_meta(meta), ds.read_rows(meta / ds.ZIP_INDEX))
    chosen = ds.select(found, n_real=3, per_group=2)
    keep, raw = tmp_path / "drive" / ds.KEEP, tmp_path / "raw"
    first_half = chosen[: len(chosen) // 2]
    ds.fetch_clips(fs, str(zips), first_half, tmp_path / "local1", raw, keep_dir=keep, do_transcode=False)
    # the runtime restarts: local disk is empty, Drive still has the first half
    fs.opens = 0
    n = ds.fetch_clips(fs, str(zips), chosen, tmp_path / "local2", raw, keep_dir=keep, do_transcode=False)
    assert n == len(chosen) - len(first_half)
    assert fs.opens <= 2  # each zip opened once, not once per clip
    names = ds.out_names(chosen)
    assert all((tmp_path / "local2" / names[c]).exists() for c in chosen)
    assert not list(keep.rglob("*.part.mp4"))


def test_a_dropped_connection_is_retried(tmp_path):
    meta, zips = _dataset(tmp_path, n=4)
    fs = FlakyFS()
    ds.index_zips(LocalFS(), ds.list_zips(fs, str(zips)), meta / ds.ZIP_INDEX)
    found, _ = ds.attach_index(ds.load_meta(meta), ds.read_rows(meta / ds.ZIP_INDEX))
    chosen = ds.select(found, n_real=1, per_group=1, split="any")
    ds.time.sleep, sleep = (lambda s: None), ds.time.sleep
    try:
        n = ds.fetch_clips(fs, str(zips), chosen, tmp_path / "local", tmp_path / "raw", do_transcode=False)
    finally:
        ds.time.sleep = sleep
    assert n == len(chosen) and fs.failed


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_transcode_caps_length_and_height(tmp_path):
    src = tmp_path / "in.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=1280x960:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100", "-t", "4",
                    "-c:v", "libx264", "-c:a", "aac", str(src)], check=True)
    dst = tmp_path / "out.mp4"
    ds.transcode(src, dst, max_seconds=2, max_height=480)
    assert 1.8 <= ds.duration_s(dst) <= 2.2
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate", "-of", "csv=p=0", str(dst)],
                       capture_output=True, text=True, check=True)
    w, h, rate = r.stdout.strip().split(",")
    assert (int(w), int(h), rate) == (640, 480, "25/1")


def test_calibration_set_of_train_split_real_clips(tmp_path):
    meta, zips = _dataset(tmp_path, n=12)
    fs = LocalFS()
    ds.index_zips(fs, ds.list_zips(fs, str(zips)), meta / ds.ZIP_INDEX)
    kw = {"n_real": 4, "per_group": 0, "split": "train", "max_gb": 1.0, "seed": 0}
    with pytest.raises(ValueError, match="calib"):
        ds.prepare(fs, str(zips), meta, tmp_path / "x", tmp_path / "wx", do_transcode=False, **kw)
    s = ds.prepare(fs, str(zips), meta, tmp_path / "drive", tmp_path / "work", do_transcode=False, name="calib", **kw)
    assert s["n_subset"] == 4 and s["categories"] == {"real": 4}
    items = lavdf.read_manifest(tmp_path / "work" / "clips" / lavdf.MANIFEST)
    assert {i.split for i in items} == {"calib"} and all(i.file.startswith("calib/") for i in items)
    test_ids = {c.source for c in ds.select(ds.load_meta(meta), n_real=99, per_group=99)}
    rows = list(csv.DictReader(open(tmp_path / "drive" / ds.DETAILS)))
    assert not {r["source"] for r in rows} & test_ids  # different people from the test subset
