import numpy as np

from forensight.evaluation.sbi_unseen import deepspeak_markdown, ffpp_markdown, summarise_deepspeak, summarise_ffpp


def _rec(f, label, s):
    return {"file": f, "label": label, "sbi_own_crop": [s], "sbi_our_crop": [s], "video": {"scores": [s]}}


def test_summarise_deepspeak_thresholds_from_calibration():
    files = [f"test/{i}.mp4" for i in range(8)]
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    recs = {f: _rec(f, y, s) for f, y, s in zip(files, labels, scores)}
    details = {f: {"group": "real" if y == 0 else ("lip sync" if i % 2 else "face swap")}
               for i, (f, y) in enumerate(zip(files, labels))}
    calib = {f"calib/{i}.mp4": _rec(f"calib/{i}.mp4", 0, s) for i, s in enumerate(np.linspace(0, 0.45, 20))}
    r = summarise_deepspeak(recs, recs, details, calib)
    assert r["clips_compared"] == 8
    assert r["overall"]["SBI, own crop (mean): fixed rule"]["auc"] == 1.0
    assert set(r["by_kind"]["video_v2 (mean)"]) == {"lip sync", "face swap"}
    assert r["at_targets"]["10%"]["fakes_caught"] == 1.0
    assert "fixed rule" in deepspeak_markdown(r)


def test_summarise_ffpp():
    recs = [{"file": "a", "label": 0, "method": "original", "sbi_own_crop": [0.1], "sbi_our_crop": [0.2]},
            {"file": "b", "label": 1, "method": "Deepfakes", "sbi_own_crop": [0.9], "sbi_our_crop": [0.8]},
            {"file": "c", "label": 1, "method": "FaceSwap", "sbi_own_crop": [0.05], "sbi_our_crop": [0.3]}]
    r = summarise_ffpp(recs)
    assert r["by_method"]["Deepfakes"]["auc"] == 1.0 and r["by_method"]["FaceSwap"]["auc"] == 0.0
    assert "in-domain" in ffpp_markdown(r)
