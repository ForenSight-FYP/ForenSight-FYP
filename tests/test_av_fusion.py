import json

import numpy as np
import pytest

from forensight.data.audio_preprocess import segments
from forensight.evaluation import score_lavdf
from forensight.fusion import av_fusion


def _rec(rng, split, cat, i):
    mv, ma = cat in ("video_fake", "both_fake"), cat in ("audio_fake", "both_fake")
    v = rng.uniform(0, 0.2, 32)
    a = rng.uniform(0, 0.2, 6)
    if mv:
        v[10:13] = rng.uniform(0.6, 1.0, 3)  # a short local fake: only 3 of 32 frames
    if ma:
        a[2] = rng.uniform(0.6, 1.0)
    f = rng.normal(5, 0.5, 120)
    if mv != ma:  # lips and voice disagree -> dip in sync confidence
        f[50:75] -= rng.uniform(3, 5)
    sync = {"offset": int(rng.integers(-1, 2)), "conf": float(f.mean()), "min_dist": float(rng.normal(7, 0.3)),
            "fconf": f.round(3).tolist(), "fconf0": f.round(3).tolist(), "fps": 25}
    return {"file": f"{split}/{i:06d}.mp4", "split": split, "category": cat, "label": int(mv or ma),
            "video_label": int(mv), "audio_label": int(ma), "fake_periods": [], "duration": 5.0,
            "video": None if split == "train" else {"frames": list(range(32)), "scores": v.tolist()},
            "audio": None if split == "train" else {"starts_s": list(range(6)), "win_s": 4.04, "scores": a.tolist()},
            "sync": sync, "notes": []}


@pytest.fixture
def scores_dir(tmp_path):
    rng = np.random.default_rng(0)
    i = 0
    for split, cats, n in (("train", ("real",), 80), ("dev", av_fusion.CATEGORIES, 40),
                           ("test", av_fusion.CATEGORIES, 40)):
        with open(tmp_path / f"{split}.jsonl", "w") as f:
            for c in cats:
                for _ in range(n):
                    f.write(json.dumps(_rec(rng, split, c, i)) + "\n")
                    i += 1
            f.write(json.dumps({"file": "bad.mp4", "split": split, "label": 0, "error": "x"}) + "\n")
    return tmp_path


def test_aggregate():
    assert av_fusion.aggregate([0.1, 0.9, 0.2, 0.8], "max") == 0.9
    assert av_fusion.aggregate([0.1, 0.9, 0.2, 0.8], "top3") == pytest.approx((0.9 + 0.8 + 0.2) / 3)
    assert np.isnan(av_fusion.aggregate([], "mean"))


def test_sync_anomaly_flags_dips_and_round_trips(tmp_path):
    rng = np.random.default_rng(1)
    real = np.stack([av_fusion.sync_features(_rec(rng, "train", "real", i)) for i in range(80)])
    odd = np.stack([av_fusion.sync_features(_rec(rng, "test", "audio_fake", i)) for i in range(20)])
    m = av_fusion.SyncAnomaly().fit(real)
    s_real, s_odd = m.score(real), m.score(odd)
    assert ((0 < s_real) & (s_real < 1)).all()
    assert np.median(s_odd) > np.percentile(s_real, 95)
    m.save(tmp_path / "a.json")
    assert np.allclose(av_fusion.SyncAnomaly.load(tmp_path / "a.json").score(odd), s_odd)


def test_run_end_to_end(scores_dir, tmp_path):
    r = av_fusion.run(scores_dir, tmp_path / "out")
    assert r["n"] == {"train_real": 80, "dev": 160, "test": 160}  # the 'error' line is skipped
    t = r["aggregator_choice_on_dev"]["video_table"]
    assert t["max"]["auc"] >= t["mean"]["auc"]  # local fakes: max is at least as good as mean
    assert len(r["combinations"]) == 7 and r["chosen_on_dev"] in r["combinations"]
    assert r["combinations"][r["chosen_on_dev"]]["weights_ok"]
    assert r["test_chosen"]["auc"] > 0.9
    t = r["test_chosen"]
    assert t["balanced_accuracy"] == pytest.approx((t["recall"] + t["specificity"]) / 2, abs=1e-3)
    assert r["test_share_fake"] == 0.75 and r["baseline_always_fake"]["accuracy"] == 0.75
    for f in ("results.json", "results.md", "fusion.json", "sync_anomaly.json"):
        assert (tmp_path / "out" / f).exists()
    md = (tmp_path / "out" / "results.md").read_text()
    assert "| video + audio + lip-sync" in md and "(chosen)" in md and "Balanced accuracy" in md
    op = r["operating_points"]["10%"]
    assert op["test_false_alarms"] <= 0.25 and 0 <= op["test_fakes_caught"] <= 1
    assert "fixed false-alarm rate" in md


def test_negative_weight_module_is_not_chosen(scores_dir, tmp_path):
    # make video anti-correlated with the label on dev and test: high = real
    for split in ("dev", "test"):
        p = scores_dir / f"{split}.jsonl"
        recs = [json.loads(x) for x in p.read_text().splitlines()]
        for r in recs:
            if r.get("video"):
                r["video"]["scores"] = [0.9 if r.get("label") == 0 else 0.05] * 32
        p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    r = av_fusion.run(scores_dir, tmp_path / "out")
    assert not r["combinations"]["video"]["weights_ok"]
    assert "video" not in r["combinations"][r["chosen_on_dev"]]["modules"]


def test_window_starts_match_segments():
    for n in (10, 100, 1000, 1234):
        x = np.arange(n, dtype=np.float32)
        starts = score_lavdf.window_starts(n, 100, 50)
        segs = segments(x, 100, 50)
        assert len(starts) == len(segs)
        if n > 100:
            assert all(segs[k][0] == s for k, s in enumerate(starts))


def test_to_25fps():
    frames = list(range(60))  # 2 s at 30 fps
    out = score_lavdf.to_25fps(frames, 30.0)
    assert len(out) == 50 and out[0] == 0 and out[-1] <= 59
    assert score_lavdf.to_25fps(frames, 25.0) is frames


class _FakeScorer(score_lavdf.LavdfScorer):
    def __init__(self, fail_on=None):
        self.calls, self.fail_on = [], fail_on
        self._sync = None

    def score_clip(self, path, modules=("video", "audio", "sync")):
        self.calls.append((str(path), modules))
        if self.fail_on and str(path).endswith(self.fail_on):
            raise RuntimeError("broken clip")
        return {"video": None, "audio": None, "sync": None, "notes": []}


def test_score_subset_resumes_and_survives_errors(tmp_path):
    from forensight.data import lavdf

    items = [lavdf.LavdfItem(f"{s}/{i:06d}.mp4", s, 0, 0, 0, "real") for i, s in enumerate(["train"] * 3 + ["dev"] * 4)]
    root = tmp_path / "root"
    root.mkdir()
    lavdf.write_manifest(items, root / lavdf.MANIFEST)
    out, local = tmp_path / "drive", tmp_path / "local"

    sc = _FakeScorer(fail_on="000004.mp4")
    s = score_lavdf.score_subset(sc, root, out, ("train", "dev"), local, save_every=2)
    assert s["dev"]["errors_this_run"] == 1
    assert [m for _, m in sc.calls[:3]] == [("sync",)] * 3
    lines = (out / "dev.jsonl").read_text().splitlines()
    assert len(lines) == 4 and "error" in json.loads(lines[1])

    # simulate a disconnect that left half a line, then resume: nothing is scored twice
    (local / "dev.jsonl").write_text("\n".join(lines[:2]) + "\n" + lines[2][:20])
    (out / "dev.jsonl").write_text("\n".join(lines[:2]) + "\n")
    sc2 = _FakeScorer()
    score_lavdf.score_subset(sc2, root, out, ("dev",), local, save_every=2)
    assert len(sc2.calls) == 2
    assert len((out / "dev.jsonl").read_text().splitlines()) == 4


def test_video_sanity_tables_and_padding():
    from forensight.evaluation import video_sanity

    t = video_sanity._auc_table([0, 0, 1, 1, 1], [[0.1, 0.2], [0.3], [0.9, 0.1], [0.8], None])
    assert t["n"] == 4 and t["faces_found_share"] == 0.8 and t["max"] == 1.0
    md = video_sanity.to_markdown({"ffpp": {k: t for k in ["all", "Deepfakes", "Face2Face", "FaceSwap",
                                                           "NeuralTextures"]} | {"mean_score_real": 0.1,
                                                                                 "mean_score_fake": 0.9},
                                   "lavdf": {"border_0.0": t, "border_0.3": t}})
    assert "| all | 4 |" in md and "| 0.3 | 4 |" in md
    framed = score_lavdf.pad_frame(np.zeros((224, 224, 3), np.uint8), 0.3)
    assert framed.shape == (224 + 2 * 67, 224 + 2 * 67, 3)


def test_reuse_rescores_only_video(tmp_path):
    from forensight.data import lavdf

    items = [lavdf.LavdfItem("train/000000.mp4", "train", 0, 0, 0, "real"),
             lavdf.LavdfItem("dev/000001.mp4", "dev", 1, 1, 0, "video_fake")]
    root = tmp_path / "root"
    root.mkdir()
    lavdf.write_manifest(items, root / lavdf.MANIFEST)
    old = tmp_path / "old"
    old.mkdir()
    (old / "train.jsonl").write_text(json.dumps({"file": "train/000000.mp4", "sync": {"conf": 5.0}}) + "\n")
    (old / "dev.jsonl").write_text(json.dumps({"file": "dev/000001.mp4", "video": {"scores": [0.1]},
                                               "audio": {"scores": [0.7]}, "sync": {"conf": 2.0}}) + "\n")

    class S(_FakeScorer):
        def score_clip(self, path, modules=("video", "audio", "sync")):
            self.calls.append((str(path), modules))
            return {"video": {"frames": [0], "scores": [0.9]}, "audio": None, "sync": None, "notes": []}

    sc = S()
    score_lavdf.score_subset(sc, root, tmp_path / "new", ("train", "dev"), tmp_path / "loc", reuse_dir=old)
    assert sc.calls == [(str(root / "dev/000001.mp4"), ("video",))]  # train copied, dev: video only
    dev = json.loads((tmp_path / "new" / "dev.jsonl").read_text())
    assert dev["video"]["scores"] == [0.9] and dev["audio"]["scores"] == [0.7] and dev["sync"]["conf"] == 2.0
    assert json.loads((tmp_path / "new" / "train.jsonl").read_text())["sync"]["conf"] == 5.0
