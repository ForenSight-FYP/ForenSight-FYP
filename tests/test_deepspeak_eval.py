import csv
import json

import numpy as np
import pytest
from test_av_fusion import _rec  # tests/ is on sys.path (pytest prepend import mode)

from forensight.evaluation import deepspeak_eval
from forensight.fusion import av_fusion


@pytest.fixture
def lavdf_fusion(tmp_path):
    rng = np.random.default_rng(0)
    scores = tmp_path / "lavdf_scores"
    scores.mkdir()
    i = 0
    for split, cats, n in (("train", ("real",), 80), ("dev", av_fusion.CATEGORIES, 40),
                           ("test", av_fusion.CATEGORIES, 40)):
        with open(scores / f"{split}.jsonl", "w") as f:
            for c in cats:
                for _ in range(n):
                    f.write(json.dumps(_rec(rng, split, c, i)) + "\n")
                    i += 1
    out = tmp_path / "lavdf_fusion"
    av_fusion.run(scores, out)
    return out


def _deepspeak(tmp_path):
    rng = np.random.default_rng(5)
    groups = [("real", "", "", "real"), ("face-swap / real voice", "facefusion", "simswap", "video_fake"),
              ("face-swap / real voice", "facefusion", "inswapper", "video_fake"),
              ("lip-sync / AI voice", "latentsync", "", "both_fake")]
    recs, details = [], []
    for g, engine, variant, cat in groups:
        for _ in range(30 if g == "real" else 15):
            r = _rec(rng, "test", cat, len(recs))
            r["file"] = f"test/{len(recs):05d}.mp4"
            recs.append(r)
            details.append({"file": r["file"], "group": g, "kind": g.split(" /")[0], "engine": engine,
                            "variant": variant, "voice": "real", "category": cat})
    recs[0]["sync"] = recs[0]["audio"] = recs[0]["video"] = None  # unreadable clip: no score at all
    d = tmp_path / "ds_scores"
    d.mkdir()
    with open(d / "test.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
        f.write(json.dumps({"file": "test/broken.mp4", "split": "test", "label": 0, "error": "x"}) + "\n")
    with open(tmp_path / "details.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(details[0]))
        w.writeheader()
        w.writerows(details)
    return d, tmp_path / "details.csv"


def test_deepspeak_eval_applies_the_saved_lavdf_system(tmp_path, lavdf_fusion):
    scores, details = _deepspeak(tmp_path)
    before = (lavdf_fusion / "fusion.json").read_text()
    r = deepspeak_eval.run(scores, details, lavdf_fusion, tmp_path / "out")
    assert (lavdf_fusion / "fusion.json").read_text() == before  # nothing refitted
    assert r["n"]["scored"] == 75 and r["n"]["errors"] == 1 and r["n"]["real"] == 30
    assert r["n"]["no_score"]["chosen system"] >= 1
    assert set(r["by_kind"]) == {"face-swap / real voice", "lip-sync / AI voice"}
    assert set(r["by_generator"]) == {"face-swap / real voice | facefusion/inswapper",
                                      "face-swap / real voice | facefusion/simswap",
                                      "lip-sync / AI voice | latentsync"}
    fs = r["by_kind"]["face-swap / real voice"]
    assert fs["n_fake"] == 30 and 0 <= fs["video"]["auc"] <= 1
    assert fs["video"]["n"] == 59  # 30 real + 30 face swaps, minus the unreadable real clip
    c = r["overall"]["chosen system"]
    assert 0 <= c["false_alarms"] <= 1 and "balanced_accuracy" in c
    md = (tmp_path / "out" / "results.md").read_text()
    assert "By generator" in md and "facefusion/simswap" in md


def test_unknown_clip_in_scores_is_an_error(tmp_path, lavdf_fusion):
    scores, details = _deepspeak(tmp_path)
    rows = list(csv.DictReader(open(details)))[1:]
    with open(details, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="not in details.csv"):
        deepspeak_eval.run(scores, details, lavdf_fusion, tmp_path / "out")
