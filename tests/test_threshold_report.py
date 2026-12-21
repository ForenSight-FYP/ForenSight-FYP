import json

import numpy as np
import pytest
from test_deepspeak_calibrate import _write
from test_deepspeak_eval import lavdf_fusion  # noqa: F401  (pytest fixture)

from forensight.evaluation import deepspeak_calibrate, deepspeak_eval
from forensight.evaluation import threshold_report as tr


def test_metrics_row_counts_and_rates():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.7, np.nan, 0.9, 0.8, 0.3, 0.6, 0.95, 0.4])
    r = tr.metrics_row(y, s, 0.5)
    assert r["n"] == 9 and r["n_real"] == 3 and r["n_fake"] == 6  # the clip without a score is left out
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (4, 2, 1, 2)
    assert r["precision"] == pytest.approx(0.8) and r["recall"] == pytest.approx(0.6667, abs=1e-4)
    assert r["specificity"] == pytest.approx(0.6667, abs=1e-4)
    assert r["balanced_accuracy"] == pytest.approx(0.6667, abs=1e-4)


def test_always_fake_baseline():
    b = tr.always_fake(np.array([1, 1, 1, 0]))
    assert b["precision"] == 0.75 and b["f1"] == pytest.approx(0.8571, abs=1e-4) and b["balanced_accuracy"] == 0.5


def test_report_reproduces_the_earlier_system_results(tmp_path, lavdf_fusion):  # noqa: F811
    calib, ds_scores, details = _write(tmp_path, lavdf_fusion)
    lavdf_scores = lavdf_fusion.parent / "lavdf_scores"
    before = (lavdf_fusion / "fusion.json").read_text()
    r = tr.run(lavdf_scores, lavdf_fusion, tmp_path / "out", ds_scores, calib)
    assert (lavdf_fusion / "fusion.json").read_text() == before  # nothing refitted
    assert list(r["settings"]) == ["lavdf_eer", "lavdf_10", "ds_cross", "ds_adapted"]
    for rows in r["settings"].values():
        assert list(rows) == list(tr.ROWS)
        for x in rows.values():
            assert x["tp"] + x["fn"] + x["fp"] + x["tn"] == x["n"]

    # LAV-DF: the system rows are the 6c numbers
    lav = json.loads((lavdf_fusion / "results.json").read_text())
    c, t = r["settings"]["lavdf_eer"]["fused"], lav["test_chosen"]
    assert (c["precision"], c["recall"], c["f1"], c["balanced_accuracy"]) == pytest.approx(
        (t["precision"], t["recall"], t["f1"], t["balanced_accuracy"]), abs=1e-4)
    c, op = r["settings"]["lavdf_10"]["fused"], lav["operating_points"]["10%"]
    assert 1 - c["specificity"] == pytest.approx(op["test_false_alarms"], abs=1e-4)
    assert c["recall"] == pytest.approx(op["test_fakes_caught"], abs=1e-4)

    # DeepSpeak: cross-dataset = 7d, adapted = 7g "both re-set" at 10%
    d = deepspeak_eval.run(ds_scores, details, lavdf_fusion, tmp_path / "d7")["overall"]["chosen system"]
    c = r["settings"]["ds_cross"]["fused"]
    assert 1 - c["specificity"] == pytest.approx(d["false_alarms"], abs=1e-4)
    assert c["recall"] == pytest.approx(d["fakes_caught"], abs=1e-4)
    g = deepspeak_calibrate.run(calib, ds_scores, details, lavdf_fusion, tmp_path / "d7g")
    g = g["variants"]["both re-set"]["at"]["10%"]
    c = r["settings"]["ds_adapted"]["fused"]
    assert 1 - c["specificity"] == pytest.approx(g["false_alarms"], abs=1e-4)
    assert c["recall"] == pytest.approx(g["fakes_caught"], abs=1e-4)

    md = (tmp_path / "out" / "results.md").read_text()
    assert "Why AUC and EER" in md and "Confusion matrix, chosen system" in md
    assert (tmp_path / "out" / "results.json").exists()


def test_lavdf_only_and_bad_calibration(tmp_path, lavdf_fusion):  # noqa: F811
    lavdf_scores = lavdf_fusion.parent / "lavdf_scores"
    r = tr.run(lavdf_scores, lavdf_fusion, tmp_path / "out")
    assert list(r["settings"]) == ["lavdf_eer", "lavdf_10"]
    calib, ds_scores, _ = _write(tmp_path, lavdf_fusion)
    lines = (calib / "calib.jsonl").read_text().splitlines()
    rec = json.loads(lines[0])
    rec["label"] = 1
    (calib / "calib.jsonl").write_text("\n".join([json.dumps(rec)] + lines[1:]) + "\n")
    with pytest.raises(ValueError, match="real clips only"):
        tr.run(lavdf_scores, lavdf_fusion, tmp_path / "out2", ds_scores, calib)
