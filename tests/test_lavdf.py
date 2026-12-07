import io
import json
import tarfile

import pytest

from forensight import FAKE, REAL
from forensight.data import lavdf


def _meta(i, split, mv, ma):
    return {"file": f"{split}/{i:06d}.mp4", "split": split, "modify_video": mv, "modify_audio": ma,
            "fake_periods": [[1.0, 1.4]] if (mv or ma) else [], "duration": 5.0,
            "original": None if not (mv or ma) else f"{split}/000000.mp4",
            "n_fakes": int(mv or ma), "video_frames": 125, "audio_channels": 1, "audio_frames": 80000,
            "transcript": "hello world", "timestamps": [[0, 1]]}


def _fake_lavdf_tar(path, n_per=6, meta_last=False):
    meta, i = [], 0
    for split in lavdf.SPLITS:
        for mv, ma in ((False, False), (True, False), (False, True), (True, True)):
            for _ in range(n_per):
                meta.append(_meta(i, split, mv, ma))
                i += 1

    def add(tf, name, data):
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))

    with tarfile.open(path, "w") as tf:
        if not meta_last:
            add(tf, "LAV-DF/metadata.json", json.dumps(meta).encode())
        for m in meta:
            add(tf, f"LAV-DF/{m['file']}", m["file"].encode())  # file content = its own name
        if meta_last:
            add(tf, "LAV-DF/metadata.json", json.dumps(meta).encode())
    return meta


def test_labels_and_categories():
    real = lavdf.item_from_meta(_meta(1, "test", False, False))
    vid = lavdf.item_from_meta(_meta(2, "test", True, False))
    aud = lavdf.item_from_meta(_meta(3, "test", False, True))
    both = lavdf.item_from_meta(_meta(4, "test", True, True))
    assert (real.label, real.category) == (REAL, "real")
    assert (vid.label, vid.video_label, vid.audio_label, vid.category) == (FAKE, FAKE, REAL, "video_fake")
    assert (aud.label, aud.video_label, aud.audio_label, aud.category) == (FAKE, REAL, FAKE, "audio_fake")
    assert both.category == "both_fake" and both.fake_periods == [[1.0, 1.4]]


def test_subset_is_balanced_deterministic_and_train_real_only():
    items = [lavdf.item_from_meta(_meta(i, s, (i // 3) % 2 == 0, (i // 6) % 2 == 0))
             for i, s in enumerate(lavdf.SPLITS * 400)]
    a = lavdf.select_subset(items, dev_per_category=10, test_per_category=20, train_real=15, seed=1)
    b = lavdf.select_subset(items, dev_per_category=10, test_per_category=20, train_real=15, seed=1)
    assert a == b
    c = lavdf.counts(a)
    assert c["train"] == {"real": 15, "video_fake": 0, "audio_fake": 0, "both_fake": 0}
    assert all(v == 10 for v in c["dev"].values()) and all(v == 20 for v in c["test"].values())
    assert len({i.file for i in a}) == len(a)


def test_subset_takes_all_when_too_few():
    items = [lavdf.item_from_meta(_meta(i, "test", False, False)) for i in range(3)]
    assert len(lavdf.select_subset(items, test_per_category=10)) == 3


def test_manifest_round_trip(tmp_path):
    items = [lavdf.item_from_meta(_meta(i, "dev", i == 1, i == 2)) for i in range(3)]
    lavdf.write_manifest(items, tmp_path / "m.csv")
    assert lavdf.read_manifest(tmp_path / "m.csv") == items
    assert lavdf.read_manifest(tmp_path / "m.csv")[1].fake_periods == [[1.0, 1.4]]


@pytest.mark.parametrize("meta_last", [False, True])
def test_prepare_and_restore(tmp_path, meta_last):
    _fake_lavdf_tar(tmp_path / "LAV-DF.tar", meta_last=meta_last)
    s = lavdf.prepare(tmp_path / "LAV-DF.tar", tmp_path / "drive", tmp_path / "work",
                      dev_per_category=2, test_per_category=3, train_real=4)
    assert s["n_subset"] == 4 + 4 * 2 + 4 * 3
    assert s["full"]["test"]["both_fake"] == 6
    for f in (lavdf.ARCHIVE, lavdf.MANIFEST, "counts.json", "lavdf_metadata.min.json"):
        assert (tmp_path / "drive" / f).exists()
    slim = json.loads((tmp_path / "drive" / "lavdf_metadata.min.json").read_text())
    assert "transcript" not in slim[0] and "timestamps" not in slim[0]

    items = lavdf.restore(tmp_path / "drive" / lavdf.ARCHIVE, tmp_path / "local")
    assert len(items) == s["n_subset"]
    assert (tmp_path / "local" / items[0].file).read_bytes() == items[0].file.encode()
    assert lavdf.restore(tmp_path / "drive" / lavdf.ARCHIVE, tmp_path / "local") == items  # second call skips


def test_strip_root():
    assert lavdf._strip_root("LAV-DF/test/000001.mp4") == ("LAV-DF/", "test/000001.mp4")
    assert lavdf._strip_root("test/000001.mp4") == ("", "test/000001.mp4")


def test_incomplete_drive_copy_is_caught(tmp_path):
    _fake_lavdf_tar(tmp_path / "LAV-DF.tar")
    lavdf.prepare(tmp_path / "LAV-DF.tar", tmp_path / "drive", tmp_path / "work",
                  dev_per_category=2, test_per_category=3, train_real=4)
    arc = tmp_path / "drive" / lavdf.ARCHIVE
    assert lavdf.check_archive(arc) is None
    good = arc.read_bytes()
    # what a half-uploaded Drive file looks like: right size so far, then zeros (tar reads it as "end")
    arc.write_bytes(good[: len(good) // 3] + b"\0" * (len(good) - len(good) // 3))
    assert "checksum" in lavdf.check_archive(arc)
    arc.write_bytes(good[: len(good) // 3])
    assert "incomplete" in lavdf.check_archive(arc)
    with pytest.raises(RuntimeError, match="Run 5a again"):
        lavdf.restore(arc, tmp_path / "local")


def test_restore_redoes_an_interrupted_restore(tmp_path):
    _fake_lavdf_tar(tmp_path / "LAV-DF.tar")
    lavdf.prepare(tmp_path / "LAV-DF.tar", tmp_path / "drive", tmp_path / "work",
                  dev_per_category=2, test_per_category=3, train_real=4)
    local = tmp_path / "local"
    local.mkdir()
    (local / lavdf.MANIFEST).write_text((tmp_path / "drive" / lavdf.MANIFEST).read_text())  # manifest, no clips
    items = lavdf.restore(tmp_path / "drive" / lavdf.ARCHIVE, local)
    assert all((local / i.file).exists() for i in items)
