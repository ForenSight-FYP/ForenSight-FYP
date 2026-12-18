import numpy as np

from forensight.evaluation.sbi_compare import sbi_crop_box, sbi_input, summarise, to_markdown


def test_sbi_crop_box_margins_and_clipping():
    assert sbi_crop_box(80, 40, 80, 160, 640, 480) == (70, 20, 170, 220)
    assert sbi_crop_box(0, 0, 80, 80, 85, 85) == (0, 0, 85, 85)


def test_sbi_input_is_rgb_unit_range():
    face = np.zeros((100, 100, 3), np.uint8)
    face[..., 0] = 255  # blue in BGR
    x = sbi_input(face)
    assert x.shape == (3, 380, 380)
    assert x[2].max() == 1.0 and x[0].max() == 0.0  # blue ends up in the last RGB channel


def test_summarise_uses_common_videos():
    files = ["Celeb-real/a.mp4", "YouTube-real/b.mp4", "Celeb-synthesis/c.mp4", "Celeb-synthesis/d.mp4"]
    lab = {f: (1 if "synthesis" in f else 0) for f in files}
    src = {f: f.split("/")[0] for f in files}
    sbi = {f: {"file": f, "label": lab[f], "source": src[f],
               "sbi_our_crop": [0.9 if lab[f] else 0.1], "sbi_own_crop": [0.8 if lab[f] else 0.2]}
           for f in files}
    v2 = {f: {"file": f, "label": lab[f], "source": src[f], "scores": [0.7 if lab[f] else 0.4]} for f in files[:3]}
    r = summarise(sbi, v2, files)
    assert r["videos_compared"] == 3
    assert r["models"]["sbi_own_crop"]["mean"]["auc"] == 1.0
    assert "SBI's own crop" in to_markdown(r)
