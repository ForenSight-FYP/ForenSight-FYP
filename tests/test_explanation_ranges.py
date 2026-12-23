import json
from pathlib import Path

import numpy as np
import pytest

from forensight.data.audio_preprocess import SAMPLE_RATE
from forensight.evaluation import explanation_ranges as er

pytest.importorskip("parselmouth")
GAP, MATCH, _, WHOLE, PART = er.CHECKS


def _voice(seconds, depth, rng, flat=None):
    """A buzzing voice whose pitch swings +-depth semitones; ``flat`` holds it still in that part."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    st = depth * np.sin(2 * np.pi * 0.7 * t + rng.random() * 6)
    if flat:
        k = (t >= flat[0]) & (t <= flat[1])
        st[k] = st[k][0]
    phase = 2 * np.pi * np.cumsum(150 * 2 ** (st / 12)) / SAMPLE_RATE
    return (0.2 * sum(np.sin(h * phase) / h for h in range(1, 10))).astype(np.float32)


def _dataset(tmp_path):
    """Fakes differ from real clips only in a flat voice in the changed part; lip-sync is the same."""
    rng = np.random.default_rng(0)
    clips = {}

    def rec(split, i, cat):
        f = f"{split}/{i:06d}.mp4"
        period = None if cat == "real" else [1.0 + rng.random(), 2.6 + rng.random()]
        clips[f] = _voice(5, rng.uniform(2, 4), rng, period if cat in er.VOICE_FAKES else None)
        return {"file": f, "split": split, "category": cat, "fake_periods": [period] if period else [],
                "sync": {"offset": int(rng.integers(-3, 4)), "conf": float(rng.normal(7, 1)),
                         "fconf": rng.normal(6, 1, 50).tolist()}}

    recs = {"train": [rec("train", i, "real") for i in range(40)],
            "dev": [rec("dev", 20 * k + i, c) for k, c in enumerate(("real", *er.ALL_FAKES)) for i in range(20)]}
    recs["dev"][0]["sync"] = None  # no face found
    clips[recs["dev"][1]["file"]] = None  # sound cannot be read
    recs["dev"].append({"file": "dev/x.mp4", "split": "dev", "category": "real", "error": "bad clip"})
    scores = tmp_path / "scores"
    scores.mkdir()
    for split, rs in recs.items():
        (scores / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))

    def loader(path):
        wav = clips["/".join(Path(path).parts[-2:])]
        if wav is None:
            raise RuntimeError("cannot read")
        return wav

    return scores, loader


def test_pitch_movement_is_measured_in_semitones():
    rng = np.random.default_rng(1)
    _, st = er.pitch_track(_voice(6, 3.0, rng))
    # a sine of +-3 semitones: 10% to 90% spans 2 * 3 * sin(0.4 * pi) = 5.7
    assert er.pitch_movement(st, 50) == pytest.approx(5.7, abs=0.5)
    assert er.pitch_movement(er.pitch_track(_voice(6, 0.0, rng))[1], 50) < 0.1
    assert np.isnan(er.pitch_movement(np.full(100, np.nan), 15))


def test_judge_uses_the_unusual_side_only():
    rng = np.random.default_rng(2)
    normal, real = rng.normal(5, 1, 500), rng.normal(5, 1, 200)
    lower, same, higher = rng.normal(2, 1, 200), rng.normal(5, 1, 200), rng.normal(8, 1, 200)
    keep = er.judge(WHOLE, normal, real, lower, n_boot=100)
    assert keep["verdict"] == "KEEP" and keep["limit"] == pytest.approx(5 - 1.645, abs=0.25)
    assert er.judge(WHOLE, normal, real, same, n_boot=100)["verdict"] == "DROP"
    assert er.judge(WHOLE, normal, real, higher, n_boot=100)["verdict"] == "DROP"  # wrong direction
    assert er.judge(GAP, normal, real, higher, n_boot=100)["verdict"] == "KEEP"


def test_judge_weak_when_the_shift_is_small():
    rng = np.random.default_rng(3)
    r = er.judge(WHOLE, np.linspace(0, 10, 1001), np.linspace(0, 10, 400), 10 * rng.random(400) ** 1.3, n_boot=200)
    assert r["auc_low"] > 0.5 and r["fake_outside"] < 2 * r["real_outside"] and r["verdict"] == "WEAK"


def test_run_finds_the_planted_flat_voice_and_nothing_else(tmp_path):
    scores, loader = _dataset(tmp_path)
    (scores / "calib.jsonl").write_text((scores / "train.jsonl").read_text())
    r = er.run(scores, tmp_path / "clips", tmp_path / "out", ds_calib=scores, loader=loader)
    by = {c["key"]: c for c in r["checks"]}
    assert set(by) == {c.key for c in er.CHECKS}
    assert by[PART.key]["verdict"] == "KEEP" and by[PART.key]["fake_outside"] == 1.0
    assert by[GAP.key]["verdict"] == by[MATCH.key]["verdict"] == "DROP"
    assert by[GAP.key]["n_real"] == 19 and by[WHOLE.key]["n_real"] == 19  # no face / no sound are left out
    assert len(r["unreadable"]) == 1
    assert r["second_dataset"][GAP.key]["limit"] == pytest.approx(by[GAP.key]["limit"])
    md = (tmp_path / "out" / "results.md").read_text()
    assert "Pitch movement, changed part only" in md and "**KEEP**" in md
    assert (tmp_path / "out" / "per_clip.csv").exists()


def test_run_never_needs_the_test_split_and_rejects_fakes_in_train(tmp_path):
    scores, loader = _dataset(tmp_path)
    assert not (scores / "test.jsonl").exists()
    recs = [json.loads(x) for x in (scores / "train.jsonl").read_text().splitlines()]
    recs[0]["category"] = "audio_fake"
    (scores / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    with pytest.raises(ValueError, match="real clips only"):
        er.run(scores, tmp_path, tmp_path / "out", loader=loader)
