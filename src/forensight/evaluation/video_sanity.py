"""Sanity check for the video module after its weak LAV-DF result (test AUC about 0.43).

Two questions, answered with the *same* code that scored LAV-DF
(forensight.evaluation.score_lavdf.video_frame_scores):

1. **Bug or domain shift?** Score FaceForensics++ c23 *test* videos (never seen in training).
   The training pipeline reached video-level AUC 0.975 there. If this code path also gets
   about 0.95 or more, the LAV-DF scoring code is fine (no label flip, crop or normalisation
   bug) and the weak LAV-DF result is a property of the data. If it is far lower, there is a
   bug between training and inference.

2. **Framing?** LAV-DF clips are already tight 224x224 face crops, so the 1.3x face box used in
   training gets cut off at the frame edge and the face fills more of the crop than in FF++.
   We score LAV-DF **dev** clips (real vs video-changed) with and without a black border
   added around the frame, so the 1.3x box fits. A large gain means part of the problem is
   our preprocessing, not the model. Dev only: test stays untouched.

    python -m forensight.evaluation.video_sanity \
        --video-checkpoint .../runs/video_effnet_b4_v2/best.pt \
        --ffpp-root .../datasets/FaceForensics++ --lavdf-root /content/lavdf_subset \
        --out .../runs/video_sanity
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from forensight.evaluation.metrics import auc
from forensight.evaluation.score_lavdf import read_all_frames, video_frame_scores
from forensight.fusion.av_fusion import AGGREGATORS, aggregate

PADS = (0.0, 0.15, 0.3)


def _auc_table(labels: list[int], per_clip: list[list[float] | None]) -> dict:
    y = np.array(labels)
    ok = np.array([s is not None and len(s) > 0 for s in per_clip])
    out = {"n": int(ok.sum()), "faces_found_share": round(float(ok.mean()), 3) if len(ok) else 0.0}
    for how in AGGREGATORS:
        s = np.array([aggregate(c, how) for c, k in zip(per_clip, ok) if k])
        out[how] = round(auc(y[ok], s), 4) if len(np.unique(y[ok])) == 2 else None
    return out


def ffpp_check(analyser, ffpp_root, splits_dir=None, n_per_class=100, num_frames=32, seed=0, log=print) -> dict:
    from forensight.data.ffpp import METHODS, build_index
    from forensight.data.video_preprocess import read_frames

    ffpp_root = Path(ffpp_root)
    items = [i for i in build_index(ffpp_root, splits_dir or ffpp_root / "splits", "test", check_exists=False)
             if i.path.exists()]
    rng = random.Random(seed)
    reals = [i for i in items if i.method == "original"]
    rng.shuffle(reals)
    chosen = reals[:n_per_class]
    per_m = max(1, n_per_class // len(METHODS))
    for m in METHODS:
        fakes = [i for i in items if i.method == m]
        rng.shuffle(fakes)
        chosen += fakes[:per_m]
    log(f"[ffpp] scoring {len(chosen)} test videos ({len(chosen) - len(reals[:n_per_class])} fake)")
    labels, scores, methods = [], [], []
    t0 = time.time()
    for k, it in enumerate(chosen, 1):
        frames = [f for _, f in read_frames(it.path, num_frames)]
        r = video_frame_scores(analyser, frames, num_frames, already_sampled=True)
        labels.append(it.label)
        scores.append(r["scores"] if r else None)
        methods.append(it.method)
        if k % 25 == 0:
            log(f"[ffpp] {k}/{len(chosen)}  {(time.time() - t0) / k:.1f} s/video")
    res = {"all": _auc_table(labels, scores)}
    for m in METHODS:
        keep = [i for i, mm in enumerate(methods) if mm in ("original", m)]
        res[m] = _auc_table([labels[i] for i in keep], [scores[i] for i in keep])
    real_mean = [aggregate(s, "mean") for s, y in zip(scores, labels) if s and y == 0]
    fake_mean = [aggregate(s, "mean") for s, y in zip(scores, labels) if s and y == 1]
    res["mean_score_real"] = round(float(np.mean(real_mean)), 4) if real_mean else None
    res["mean_score_fake"] = round(float(np.mean(fake_mean)), 4) if fake_mean else None
    return res


def lavdf_framing_check(analyser, lavdf_root, n_per_class=150, num_frames=32, pads=PADS, split="dev",
                        seed=0, log=print) -> dict:
    from forensight.data.lavdf import MANIFEST, read_manifest

    root = Path(lavdf_root)
    items = [i for i in read_manifest(root / MANIFEST) if i.split == split]
    rng = random.Random(seed)
    real = [i for i in items if i.category == "real"]
    fake = [i for i in items if i.video_label == 1]
    rng.shuffle(real)
    rng.shuffle(fake)
    chosen = real[:n_per_class] + fake[:n_per_class]
    log(f"[lavdf {split}] scoring {len(chosen)} clips at border sizes {list(pads)}")
    labels, per_pad = [], {p: [] for p in pads}
    t0 = time.time()
    for k, it in enumerate(chosen, 1):
        frames, _ = read_all_frames(root / it.file)
        labels.append(it.video_label)
        for p in pads:
            r = video_frame_scores(analyser, frames, num_frames, pad=p)
            per_pad[p].append(r["scores"] if r else None)
        if k % 25 == 0:
            log(f"[lavdf] {k}/{len(chosen)}  {(time.time() - t0) / k:.1f} s/clip")
    return {f"border_{p}": _auc_table(labels, per_pad[p]) for p in pads}


def to_markdown(r: dict) -> str:
    def f(x):
        return "n/a" if x is None else f"{x:.4f}"

    L = ["# Video module sanity check", ""]
    if "ffpp" in r:
        ff = r["ffpp"]
        L += ["## FF++ c23 test videos, scored with the LAV-DF code path",
              "(Training pipeline result on FF++ test: AUC 0.9754.)", "",
              "| Fakes | n | mean | max | top3 |", "|---|---|---|---|---|"]
        for k in ["all", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]:
            t = ff[k]
            L.append(f"| {k} | {t['n']} | {f(t['mean'])} | {f(t['max'])} | {f(t['top3'])} |")
        L += ["", f"Average score: real {f(ff['mean_score_real'])}, fake {f(ff['mean_score_fake'])}.", ""]
    if "lavdf" in r:
        L += ["## LAV-DF dev, real vs video-changed, with a black border added", "",
              "| Border | n | faces found | mean | max | top3 |", "|---|---|---|---|---|---|"]
        for k, t in r["lavdf"].items():
            L.append(f"| {k.split('_')[1]} | {t['n']} | {t['faces_found_share']} | {f(t['mean'])} | {f(t['max'])} "
                     f"| {f(t['top3'])} |")
        L.append("")
    return "\n".join(L)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Video module sanity check (FF++ test + LAV-DF framing).")
    p.add_argument("--video-checkpoint", required=True)
    p.add_argument("--ffpp-root", default=None)
    p.add_argument("--lavdf-root", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--n-ffpp", type=int, default=100, help="real test videos (and as many fakes)")
    p.add_argument("--n-lavdf", type=int, default=150, help="real dev clips (and as many video fakes)")
    p.add_argument("--num-frames", type=int, default=32)
    args = p.parse_args(argv)

    from forensight.inference import Analyser

    analyser = Analyser(args.video_checkpoint, use_audio=False, num_frames=args.num_frames)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    if args.ffpp_root:
        res["ffpp"] = ffpp_check(analyser, args.ffpp_root, n_per_class=args.n_ffpp, num_frames=args.num_frames)
        (out / "results.json").write_text(json.dumps(res, indent=2))
    if args.lavdf_root:
        res["lavdf"] = lavdf_framing_check(analyser, args.lavdf_root, n_per_class=args.n_lavdf,
                                           num_frames=args.num_frames)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (out / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
