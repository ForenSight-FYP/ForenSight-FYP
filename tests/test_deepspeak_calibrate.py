import csv
import json

import numpy as np
import pytest
from test_av_fusion import _rec
from test_deepspeak_eval import lavdf_fusion  # noqa: F401  (pytest fixture)

from forensight.evaluation import deepspeak_calibrate as dc


def _shift(r, k=4.0):
    """Another camera setting: every clip's lip-sync confidence sits higher than on LAV-DF."""
    s = r["sync"]
    s["fconf"] = [x + k for x in s["fconf"]]
    s["fconf0"] = [x + k for x in s["fconf0"]]
    s["conf"] += k
    return r


def _write(tmp_path, lavdf_dir):
    rng = np.random.default_rng(7)
    calib = [_shift(dict(_rec(rng, "test", "real", i), split="calib", file=f"calib/{i:04d}.mp4")) for i in range(200)]
    test, details = [], []
    for g, cat, n in (("real", "real", 100), ("face-swap / real voice", "video_fake", 50),
                      ("lip-sync / AI voice", "both_fake", 50)):
        for _ in range(n):
            r = _shift(_rec(rng, "test", cat, len(test)))
            r["file"] = f"test/{len(test):05d}.mp4"
            test.append(r)
            details.append({"file": r["file"], "group": g, "engine": "e", "variant": "", "category": cat})
    for d, name, recs in ((tmp_path / "calib_scores", "calib", calib), (tmp_path / "ds_scores", "test", test)):
        d.mkdir()
        (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    with open(tmp_path / "details.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(details[0]))
        w.writeheader()
        w.writerows(details)
    return tmp_path / "calib_scores", tmp_path / "ds_scores", tmp_path / "details.csv"


def test_calibrating_on_real_target_footage_brings_false_alarms_to_target(tmp_path, lavdf_fusion):  # noqa: F811
    calib, scores, details = _write(tmp_path, lavdf_fusion)
    before = (lavdf_fusion / "fusion.json").read_text()
    r = dc.run(calib, scores, details, lavdf_fusion, tmp_path / "out")
    assert (lavdf_fusion / "fusion.json").read_text() == before
    v = r["variants"]
    assert list(v) == [name for name, _, _ in dc.VARIANTS]
    base, both = v["LAV-DF (as 7d)"]["at"]["10%"], v["both re-set"]["at"]["10%"]
    assert base["false_alarms"] > 0.3  # the shifted domain looks abnormal to the LAV-DF model
    assert both["false_alarms"] < 0.25  # thresholds from same-setting real clips land near the target
    assert r["n"]["calib_real"] == 200
    assert (tmp_path / "out" / "sync_anomaly_deepspeak_real.json").exists()
    md = (tmp_path / "out" / "results.md").read_text()
    assert "both re-set" in md and "10% target" in md


def test_calibration_set_must_be_real_only_and_separate(tmp_path, lavdf_fusion):  # noqa: F811
    calib, scores, details = _write(tmp_path, lavdf_fusion)
    lines = (calib / "calib.jsonl").read_text().splitlines()
    r = json.loads(lines[0])
    r["label"] = 1
    (calib / "calib.jsonl").write_text("\n".join([json.dumps(r)] + lines[1:]) + "\n")
    with pytest.raises(ValueError, match="real clips only"):
        dc.run(calib, scores, details, lavdf_fusion, tmp_path / "out")
    r["label"], r["file"] = 0, "test/00000.mp4"
    (calib / "calib.jsonl").write_text("\n".join([json.dumps(r)] + lines[1:]) + "\n")
    with pytest.raises(ValueError, match="overlap"):
        dc.run(calib, scores, details, lavdf_fusion, tmp_path / "out")
