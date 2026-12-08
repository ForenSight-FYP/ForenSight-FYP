"""Lip-sync module: pretrained SyncNet (Chung & Zisserman, ACCV Workshops 2016).

SyncNet turns 5 video frames (0.2 s of mouth movement) and the matching 0.2 s of audio
(MFCC) into two embeddings; a small distance means the lips match the sound. We do not
train it. We use the official ``syncnet_v2.model`` weights from VGG Oxford
(scripts/setup_syncnet.sh) and follow the official evaluation code
(github.com/joonson/syncnet_python, SyncNetInstance.evaluate), so the numbers are the
standard "AV offset", "min dist" and "confidence" values, plus a per-frame confidence
curve. A dip in that curve marks the moment where lips and voice stop matching, which is
what a local lip-sync or voice edit (LAV-DF) looks like.

The network definition below is copied from SyncNetModel.py in syncnet_python
(Copyright (c) 2016-present Joon Son Chung, MIT licence) so the weights load unchanged.

Input conventions (as in the official code): 25 fps, 16 kHz mono audio, 224x224 face crops
in BGR order with raw 0-255 values; 4 MFCC frames per video frame.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

FPS = 25
SAMPLE_RATE = 16_000
SIZE = 224
SHA256 = "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442"


class SyncNetModel(nn.Module):
    """``S`` from syncnet_python/SyncNetModel.py (layer names kept for the state dict)."""

    def __init__(self, num_layers_in_fc_layers: int = 1024):
        super().__init__()
        self.netcnnaud = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 1), stride=(1, 1)),
            nn.Conv2d(64, 192, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(192), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 3), stride=(1, 2)),
            nn.Conv2d(192, 384, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(384), nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2)),
            nn.Conv2d(256, 512, kernel_size=(5, 4), padding=(0, 0)),
            nn.BatchNorm2d(512), nn.ReLU(),
        )
        self.netfcaud = nn.Sequential(
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, num_layers_in_fc_layers),
        )
        self.netfclip = nn.Sequential(
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, num_layers_in_fc_layers),
        )
        self.netcnnlip = nn.Sequential(
            nn.Conv3d(3, 96, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=0),
            nn.BatchNorm3d(96), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
            nn.Conv3d(96, 256, kernel_size=(1, 5, 5), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
            nn.Conv3d(256, 512, kernel_size=(1, 6, 6), padding=0),
            nn.BatchNorm3d(512), nn.ReLU(inplace=True),
        )

    def forward_aud(self, x: torch.Tensor) -> torch.Tensor:
        mid = self.netcnnaud(x)
        return self.netfcaud(mid.view(mid.size(0), -1))

    def forward_lip(self, x: torch.Tensor) -> torch.Tensor:
        mid = self.netcnnlip(x)
        return self.netfclip(mid.view(mid.size(0), -1))


def load_weights(model: SyncNetModel, path: str | Path) -> None:
    """Load syncnet_v2.model. It was saved by an old PyTorch, so BatchNorm layers have no
    ``num_batches_tracked`` entries (unused at inference); any other mismatch is an error."""
    import hashlib

    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{path} is damaged or incomplete (SHA-256 mismatch). Delete it and run "
                           "scripts/setup_syncnet.sh again.")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # very old pickle format; the file's SHA-256 was checked above
        state = torch.load(path, map_location="cpu", weights_only=False)
    state = {k.removeprefix("__S__."): v for k, v in state.items()}
    res = model.load_state_dict(state, strict=False)
    bad = [k for k in res.missing_keys if not k.endswith("num_batches_tracked")] + list(res.unexpected_keys)
    if bad:
        raise RuntimeError(f"syncnet_v2.model does not match the SyncNet network: {bad[:5]}")


def mfcc(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """13 x N MFCC at 100 frames/s, exactly as the official code (int16-scaled input)."""
    import python_speech_features

    x = np.asarray(audio, dtype=np.float64)
    if np.abs(x).max(initial=0.0) <= 1.0:  # float audio in [-1, 1] -> int16 scale like wavfile.read
        x = x * 32768.0
    return np.asarray(python_speech_features.mfcc(x, sample_rate), dtype=np.float32).T


def _medfilt(x: np.ndarray, k: int = 9) -> np.ndarray:
    from scipy.signal import medfilt

    if len(x) == 0:
        return x
    k = min(k, len(x) if len(x) % 2 else len(x) - 1)
    return medfilt(x, kernel_size=max(k, 1)) if k > 1 else x


def _interp_boxes(known: dict[int, tuple[int, int, int, int]], n: int) -> np.ndarray | None:
    """Fill a box (cx, cy, half-size) for every frame from boxes found on some frames."""
    if not known:
        return None
    idx = np.array(sorted(known))
    vals = np.array([[x + w / 2, y + h / 2, max(w, h) / 2] for x, y, w, h in (known[i] for i in idx)])
    out = np.stack([np.interp(np.arange(n), idx, vals[:, j]) for j in range(3)], axis=1)
    out[:, 2] = _medfilt(out[:, 2], 13)  # steady box size, as the official pipeline
    return out


def face_track(frames: list[np.ndarray], cropper=None, every: int = 5, crop_scale: float = 0.4) -> np.ndarray | None:
    """224x224 face crops for every frame, in the framing SyncNet was trained on.

    Clips that are already square face crops (VoxCeleb2 / LAV-DF are 224x224) are only
    resized. Otherwise faces are detected every ``every`` frames, the box is interpolated
    in between, and the crop follows syncnet_python's crop_video (box padded by
    ``crop_scale``, shifted down to include mouth and chin, grey padding outside the image).
    """
    import cv2

    if not frames:
        return None
    h, w = frames[0].shape[:2]
    if h == w and h <= 256:
        return np.stack([f if f.shape[0] == SIZE else cv2.resize(f, (SIZE, SIZE)) for f in frames])
    if cropper is None:
        from forensight.data.video_preprocess import FaceCropper

        cropper = FaceCropper()
    known = {}
    for i in range(0, len(frames), every):
        box = cropper.detect(frames[i])
        if box is not None:
            known[i] = box
    track = _interp_boxes(known, len(frames))
    if track is None:
        return None
    out = []
    for f, (cx, cy, bs) in zip(frames, track):
        bsi = int(bs * (1 + 2 * crop_scale))
        pad = np.pad(f, ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=110)
        my, mx = cy + bsi, cx + bsi
        face = pad[int(my - bs):int(my + bs * (1 + 2 * crop_scale)),
                   int(mx - bs * (1 + crop_scale)):int(mx + bs * (1 + crop_scale))]
        out.append(cv2.resize(face, (SIZE, SIZE)))
    return np.stack(out)


class SyncScorer:
    def __init__(self, weights: str | Path = "third_party/syncnet/syncnet_v2.model", device: str | None = None,
                 vshift: int = 15, batch_size: int = 32, model: SyncNetModel | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.vshift, self.batch_size = vshift, batch_size
        if model is None:
            weights = Path(weights)
            if not weights.exists():
                raise FileNotFoundError(f"SyncNet weights not found at {weights}. Run scripts/setup_syncnet.sh first.")
            model = SyncNetModel()
            load_weights(model, weights)
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def score(self, faces: np.ndarray, audio: np.ndarray) -> dict | None:
        """faces: (T, 224, 224, 3) BGR uint8 at 25 fps; audio: 16 kHz mono. None if too short."""
        cc = mfcc(audio)
        n = min(len(faces), cc.shape[1] // 4) - 5
        if n < 2:
            return None
        vid = torch.from_numpy(np.ascontiguousarray(faces[: n + 4].transpose(3, 0, 1, 2))).float()  # 3,T,H,W
        aud = torch.from_numpy(cc).float()
        im_feat, cc_feat = [], []
        for i in range(0, n, self.batch_size):
            js = range(i, min(n, i + self.batch_size))
            im_in = torch.stack([vid[:, j:j + 5] for j in js]).to(self.device)
            cc_in = torch.stack([aud[None, :, j * 4:j * 4 + 20] for j in js]).to(self.device)
            im_feat.append(self.model.forward_lip(im_in).cpu())
            cc_feat.append(self.model.forward_aud(cc_in).cpu())
        im_feat, cc_feat = torch.cat(im_feat), torch.cat(cc_feat)

        v = self.vshift
        padded = torch.nn.functional.pad(cc_feat, (0, 0, v, v))
        win = 2 * v + 1
        # dists[i, k]: distance between video window i and audio window i + k - v (official calc_pdist)
        dists = torch.stack([
            torch.nn.functional.pairwise_distance(im_feat[[i]].repeat(win, 1), padded[i:i + win]) for i in range(n)
        ]).numpy()
        mdist = dists.mean(axis=0)
        best = int(mdist.argmin())
        med = float(np.median(mdist))
        fconf = _medfilt(med - dists[:, best], 9)   # official framewise confidence (at the best offset)
        fconf0 = _medfilt(med - dists[:, v], 9)     # same at zero offset (real speech should be in sync)
        return {
            "offset": v - best,
            "conf": med - float(mdist[best]),
            "min_dist": float(mdist[best]),
            "fconf": np.round(fconf, 3).tolist(),
            "fconf0": np.round(fconf0, 3).tolist(),
            "fps": FPS,
        }
