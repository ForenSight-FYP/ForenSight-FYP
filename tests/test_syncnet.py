import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("python_speech_features")

from forensight.models import syncnet  # noqa: E402


@pytest.fixture(scope="module")
def scorer():
    torch.manual_seed(0)
    return syncnet.SyncScorer(model=syncnet.SyncNetModel(), device="cpu", batch_size=8)


def test_embeddings_have_the_official_shapes():
    m = syncnet.SyncNetModel().eval()
    with torch.no_grad():
        assert m.forward_lip(torch.zeros(2, 3, 5, 224, 224)).shape == (2, 1024)
        assert m.forward_aud(torch.zeros(2, 1, 13, 20)).shape == (2, 1024)
    keys = m.state_dict().keys()
    assert "netcnnaud.0.weight" in keys and "netfclip.3.bias" in keys  # names used in syncnet_v2.model


def test_mfcc_rate_is_four_per_video_frame():
    cc = syncnet.mfcc(np.zeros(16000, dtype=np.float32) + 1e-3)
    assert cc.shape[0] == 13 and 96 <= cc.shape[1] <= 100


def test_score_outputs(scorer):
    rng = np.random.default_rng(0)
    faces = rng.integers(0, 255, (40, 224, 224, 3), dtype=np.uint8)
    audio = rng.normal(0, 0.1, 16000 * 2).astype(np.float32)  # 2 s, 50 frames of audio
    r = scorer.score(faces, audio)
    assert set(r) >= {"offset", "conf", "min_dist", "fconf", "fconf0"}
    assert -15 <= r["offset"] <= 15 and r["conf"] >= 0
    assert len(r["fconf"]) == len(r["fconf0"]) == 35  # 40 frames - 5
    assert scorer.score(faces[:5], audio) is None  # too short


def test_face_track_square_and_detected():
    sq = [np.zeros((224, 224, 3), np.uint8)] * 3
    assert syncnet.face_track(sq).shape == (3, 224, 224, 3)

    class Det:
        def detect(self, f):
            return (100, 80, 60, 60)

    wide = [np.zeros((360, 640, 3), np.uint8)] * 12
    out = syncnet.face_track(wide, Det(), every=5)
    assert out.shape == (12, 224, 224, 3)

    class Nobody:
        def detect(self, f):
            return None

    assert syncnet.face_track(wide, Nobody()) is None


def test_interp_boxes():
    t = syncnet._interp_boxes({0: (0, 0, 10, 10), 10: (10, 0, 10, 10)}, 11)
    assert t.shape == (11, 3) and t[5, 0] == pytest.approx(10.0)


def test_load_weights_accepts_old_batchnorm_files(tmp_path, monkeypatch):
    src = syncnet.SyncNetModel().state_dict()
    old = {k: v for k, v in src.items() if not k.endswith("num_batches_tracked")}  # pre-0.4 PyTorch save
    torch.save(old, tmp_path / "w.model")
    import hashlib

    monkeypatch.setattr(syncnet, "SHA256", hashlib.sha256((tmp_path / "w.model").read_bytes()).hexdigest())
    m = syncnet.SyncNetModel()
    syncnet.load_weights(m, tmp_path / "w.model")
    assert torch.equal(m.state_dict()["netcnnaud.0.weight"], src["netcnnaud.0.weight"])
    torch.save({"something.else": torch.zeros(1)}, tmp_path / "bad.model")
    monkeypatch.setattr(syncnet, "SHA256", hashlib.sha256((tmp_path / "bad.model").read_bytes()).hexdigest())
    with pytest.raises(RuntimeError, match="does not match"):
        syncnet.load_weights(syncnet.SyncNetModel(), tmp_path / "bad.model")
    (tmp_path / "half.model").write_bytes((tmp_path / "w.model").read_bytes()[:1000])
    with pytest.raises(RuntimeError, match="damaged or incomplete"):
        syncnet.load_weights(syncnet.SyncNetModel(), tmp_path / "half.model")
