import json

import pytest

from forensight.evaluation.celebdf_eval import find_root, read_test_list, summarise, to_markdown


def test_read_list_flips_labels(tmp_path):
    (tmp_path / "Celeb-DF-v2").mkdir()
    lst = tmp_path / "Celeb-DF-v2" / "List_of_testing_videos.txt"
    lst.write_text("1 YouTube-real/00170.mp4\n1 Celeb-real/id0_0001.mp4\n0 Celeb-synthesis/id0_id1_0000.mp4\n")
    assert find_root(tmp_path) == tmp_path / "Celeb-DF-v2"
    items = read_test_list(lst)
    assert [i.label for i in items] == [0, 0, 1]
    assert items[2].source == "Celeb-synthesis"


def test_read_list_rejects_mismatch(tmp_path):
    lst = tmp_path / "List_of_testing_videos.txt"
    lst.write_text("1 Celeb-synthesis/id0_id1_0000.mp4\n")
    with pytest.raises(ValueError):
        read_test_list(lst)


def test_summarise():
    recs = [
        {"file": "Celeb-real/a.mp4", "label": 0, "source": "Celeb-real", "scores": [0.1, 0.2]},
        {"file": "YouTube-real/b.mp4", "label": 0, "source": "YouTube-real", "scores": [0.3, 0.1]},
        {"file": "Celeb-synthesis/c.mp4", "label": 1, "source": "Celeb-synthesis", "scores": [0.8, 0.9]},
        {"file": "Celeb-synthesis/d.mp4", "label": 1, "source": "Celeb-synthesis", "scores": [0.6, 0.7]},
        {"file": "Celeb-synthesis/e.mp4", "label": 1, "source": "Celeb-synthesis", "scores": []},
    ]
    r = summarise(recs)
    assert r["videos_scored"] == 4 and r["no_face_or_error"] == ["Celeb-synthesis/e.mp4"]
    assert r["video_mean"]["auc"] == 1.0 and r["video_max"]["auc"] == 1.0
    assert r["frame_level"]["n"] == 8
    json.dumps(r)
    assert "system rule" in to_markdown(r)
