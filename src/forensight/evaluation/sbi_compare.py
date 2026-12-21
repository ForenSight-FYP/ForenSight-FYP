"""Option B, step 2: compare video v2 with the published Self-Blended Images (SBI) model on Celeb-DF v2.

SBI (Shiohara and Yamasaki, CVPR 2022) is the same EfficientNet-B4 network as video v2, but
trained on "self-blended" real faces instead of FF++'s fakes. The authors publish weights
trained on FF++ c23 (``FFc23.tar``; academic, non-commercial research use only) and report
video-level AUC 0.9318 on Celeb-DF v2 for their FF++ raw weights.

This scores the same 517 Celeb-DF test videos as 8a, from the same 32 frames and the same face
detector, with the SBI weights, in two ways:

* ``sbi_our_crop``: our 1.3x square face crop (exactly the crops video v2 saw in 8a), so the
  only difference from v2 is the model;
* ``sbi_own_crop``: SBI's own test-time crop (detector box plus 1/8 of its width and height on
  each side, resized to 380x380 without keeping the aspect ratio), which is what its weights
  were trained for.

SBI's input is RGB / 255 with no further normalisation, and its fake score is softmax[:, 1].
Its video score is the mean over frames, which is also reported here.

Video v2's scores are read from 8a's ``scores.jsonl``, so the table compares all three on the
same videos. Nothing is fitted or chosen: Celeb-DF is a test set here.

Our face detector is MediaPipe, SBI's is RetinaFace, so its own-crop numbers may sit a little
below the published ones even with identical weights.

    python -m forensight.evaluation.sbi_compare \
        --root .../datasets/Celeb-DF --sbi-weights .../weights/sbi/FFc23.tar \
        --v2-scores .../runs/celebdf_video_v2/scores.jsonl --out .../runs/celebdf_sbi_c23
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from forensight.evaluation.celebdf_eval import (
    FAKE_DIR,
    LIST_NAME,
    REAL_DIRS,
    _auc_eer,
    _load_done,
    find_root,
    read_test_list,
)
from forensight.fusion.av_fusion import aggregate

IMAGE_SIZE = 380
VARIANTS = ("sbi_our_crop", "sbi_own_crop")


def sbi_crop_box(x: int, y: int, w: int, h: int, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """SBI's test-time crop (``crop_face(..., crop_by_bbox=True, phase='test')``): the box plus
    w/8 left and right and h/8 above and below, clipped to the image."""
    mw, mh = w / 8, h / 8
    x0 = int(max(0, x - mw))
    y0 = int(max(0, y - mh))
    x1 = int(min(img_w, x + w + mw))
    y1 = int(min(img_h, y + h + mh))
    return x0, y0, x1, y1


def sbi_input(face_bgr: np.ndarray) -> np.ndarray:
    """RGB, /255, CHW: what SBI's inference code feeds the network."""
    import cv2

    if face_bgr.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        face_bgr = cv2.resize(face_bgr, (IMAGE_SIZE, IMAGE_SIZE))
    rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def load_sbi(weights: str | Path, device):
    """EfficientNet-B4 with a 2-class head, as in SBI's ``Detector`` (its parameters live under
    ``net.``). Built with ``from_name``: the checkpoint holds every weight, so nothing is
    downloaded."""
    import torch
    from efficientnet_pytorch import EfficientNet
    from torch import nn

    class Detector(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = EfficientNet.from_name("efficientnet-b4", num_classes=2)

        def forward(self, x):
            return self.net(x)

    try:
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    except Exception:  # older checkpoints can hold extra Python objects
        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model = Detector()
    model.load_state_dict(state)
    return model.to(device).eval()


class SbiScorer:
    """SBI fake scores for given frames, with our 1.3x square crop and with SBI's own crop.
    The largest face per frame (as in all ForenSight scoring) is used."""

    def __init__(self, model, device, cropper, batch_size: int = 16):
        self.model, self.device, self.cropper, self.batch_size = model, device, cropper, batch_size

    def _run(self, batch):
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(batch), self.batch_size):
                x = torch.from_numpy(np.stack(batch[i:i + self.batch_size])).to(self.device)
                out.append(self.model(x).float().softmax(1)[:, 1].cpu().numpy())
        return np.round(np.concatenate(out), 4).tolist() if out else []

    def score_frames(self, frames) -> dict:
        """``frames``: [(frame_index, BGR frame)]. Returns frame indices with a face and both
        score lists."""
        import cv2

        from forensight.data.video_preprocess import expand_box

        ours, own, idxs = [], [], []
        for idx, fr in frames:
            box = self.cropper.detect(fr)
            if box is None:
                continue
            h, w = fr.shape[:2]
            a = expand_box(*box, self.cropper.scale, w, h)
            b = sbi_crop_box(*box, w, h)
            if a[2] <= a[0] or a[3] <= a[1] or b[2] <= b[0] or b[3] <= b[1]:
                continue
            ours.append(sbi_input(cv2.resize(fr[a[1]:a[3], a[0]:a[2]], (IMAGE_SIZE, IMAGE_SIZE),
                                             interpolation=cv2.INTER_AREA)))
            own.append(sbi_input(cv2.resize(fr[b[1]:b[3], b[0]:b[2]], (IMAGE_SIZE, IMAGE_SIZE))))
            idxs.append(int(idx))
        return {"frames": idxs, "sbi_our_crop": self._run(ours), "sbi_own_crop": self._run(own)}


def make_scorer(weights: str | Path) -> SbiScorer:
    import torch

    from forensight.data.video_preprocess import FaceCropper

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[sbi] device {device}")
    cropper = FaceCropper()  # same detector and 1.3x scale as every other ForenSight run
    print(f"[sbi] face detector: {cropper.backend}")
    return SbiScorer(load_sbi(weights, device), device, cropper)


def score_videos(scorer: SbiScorer, root: Path, items, out_jsonl: Path, num_frames: int = 32,
                 log=print) -> None:
    from forensight.data.video_preprocess import read_frames

    done = _load_done(out_jsonl)
    todo = [it for it in items if it.rel not in done]
    log(f"[sbi] {len(done)} done, {len(todo)} to score")
    t0, errors = time.time(), 0
    tmp = Path(tempfile.mkdtemp(prefix="sbi_"))
    with out_jsonl.open("a") as f:
        for k, it in enumerate(todo, 1):
            rec = {"file": it.rel, "label": it.label, "source": it.source, "frames": [],
                   **{v: [] for v in VARIANTS}}
            try:
                local = tmp / Path(it.rel).name
                shutil.copyfile(root / it.rel, local)
                frames = read_frames(local, num_frames)
                local.unlink(missing_ok=True)
                rec.update(scorer.score_frames(frames))
            except Exception as e:
                errors += 1
                rec["error"] = f"{type(e).__name__}: {e}"
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if k % 25 == 0 or k == len(todo):
                per = (time.time() - t0) / k
                log(f"[sbi] {k}/{len(todo)}  {per:.1f} s/video  about {per * (len(todo) - k) / 60:.0f} min left"
                    f"  errors {errors}")
    shutil.rmtree(tmp, ignore_errors=True)


def summarise(sbi: dict[str, dict], v2: dict[str, dict], files: list[str]) -> dict:
    """Compare on videos that every model scored, so the AUCs are on exactly the same set."""
    keep = [f for f in files if f in sbi and f in v2 and v2[f].get("scores")
            and all(sbi[f].get(v) for v in VARIANTS)]
    lists = {"video_v2": [v2[f]["scores"] for f in keep],
             **{v: [sbi[f][v] for f in keep] for v in VARIANTS}}
    y = [sbi[f]["label"] for f in keep]
    src = [sbi[f]["source"] for f in keep]
    out = {"videos_compared": len(keep), "models": {}}
    for name, per_video in lists.items():
        row = {how: _auc_eer(y, [aggregate(s, how) for s in per_video]) for how in ("mean", "max")}
        row["frame_level"] = _auc_eer([lab for lab, s in zip(y, per_video) for _ in s],
                                      [x for s in per_video for x in s])
        for real_src in REAL_DIRS:
            sel = [i for i, s in enumerate(src) if s in (real_src, FAKE_DIR)]
            row[f"{real_src}_vs_fake"] = _auc_eer([y[i] for i in sel],
                                                  [aggregate(per_video[i], "mean") for i in sel])["auc"]
        for lab, nm in ((0, "real"), (1, "fake")):
            m = [aggregate(s, "mean") for s, yy in zip(per_video, y) if yy == lab]
            row[f"average_score_{nm}"] = round(float(np.mean(m)), 4) if m else None
        out["models"][name] = row
    return out


def to_markdown(r: dict) -> str:
    def f(x):
        return "n/a" if x is None else f"{x:.4f}"

    names = {"video_v2": "video v2 (ours, FF++ c23), from 8a",
             "sbi_our_crop": "SBI (FF++ c23 weights), our crop",
             "sbi_own_crop": "SBI (FF++ c23 weights), SBI's own crop"}
    L = ["# Celeb-DF v2 test set: video v2 vs SBI", "",
         f"Same {r['videos_compared']} videos, same 32 frames, same face detector. Nothing fitted.", "",
         "| Model | AUC (mean of frames) | EER (mean) | AUC (max) | EER (max) | frame-level AUC |",
         "|---|---|---|---|---|---|"]
    for k, t in r["models"].items():
        L.append(f"| {names[k]} | {f(t['mean']['auc'])} | {f(t['mean']['eer'])} | {f(t['max']['auc'])} "
                 f"| {f(t['max']['eer'])} | {f(t['frame_level']['auc'])} |")
    L += ["", "| Model | Celeb-real vs fakes | YouTube-real vs fakes | average score real | average score fake |",
          "|---|---|---|---|---|"]
    for k, t in r["models"].items():
        L.append(f"| {names[k]} | {f(t['Celeb-real_vs_fake'])} | {f(t['YouTube-real_vs_fake'])} "
                 f"| {f(t['average_score_real'])} | {f(t['average_score_fake'])} |")
    L += ["", "Published (SBI paper, FF++ raw weights, RetinaFace crops): Celeb-DF v2 video-level AUC 0.9318.", ""]
    return "\n".join(L)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Celeb-DF v2: video v2 vs the published SBI weights.")
    p.add_argument("--root", required=True)
    p.add_argument("--sbi-weights", required=True)
    p.add_argument("--v2-scores", required=True, help="scores.jsonl from 8a (celebdf_eval)")
    p.add_argument("--out", required=True)
    p.add_argument("--num-frames", type=int, default=32)
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args(argv)

    root = find_root(args.root)
    items = read_test_list(root / LIST_NAME)
    v2 = _load_done(Path(args.v2_scores))
    if len(v2) < len(items):
        raise SystemExit(f"8a has scored only {len(v2)} of {len(items)} videos: finish 8a first")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / "scores.jsonl"
    if not args.report_only:
        score_videos(make_scorer(args.sbi_weights), root, items, jsonl, args.num_frames)
    sbi = _load_done(jsonl)
    res = summarise(sbi, v2, [it.rel for it in items])
    res["sbi_weights"] = args.sbi_weights
    (out / "results.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (out / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
