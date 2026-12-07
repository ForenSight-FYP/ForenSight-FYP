"""Train the frame-level video detector on preprocessed face crops.

    python -m forensight.training.train_video --config configs/video_effnet.yaml
    python -m forensight.training.train_video --config configs/video_effnet.yaml train.epochs=1  # smoke run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from forensight.config import load_config
from forensight.data.datasets import FaceFrameDataset
from forensight.evaluation import metrics
from forensight.evaluation.aggregate import aggregate
from forensight.models.video import FrameDetector
from forensight.training.common import fit, pick_device, predict, seed_everything


def video_report(keys, probs, labels) -> dict:
    """Video-level metrics (mean over a video's frames) overall and per FF++ method
    (real videos vs that method's fakes). Keys are "<method>/<video_id>"."""
    vk, vp, vl = aggregate(keys, probs, labels, how="mean")
    out = {"overall": metrics.full_report(vl, vp), "n_videos": len(vk)}
    methods = sorted({k.split("/", 1)[0] for k, y in zip(vk, vl) if y == 1})
    for m in methods:
        keep = [i for i, k in enumerate(vk) if vl[i] == 0 or k.split("/", 1)[0] == m]
        y, p = vl[keep], vp[keep]
        out[m] = {"auc": round(metrics.auc(y, p), 4), "eer": round(metrics.eer(y, p)[0], 4),
                  "n_fake": int(y.sum())}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.get("seed", 42))

    d, t = cfg["data"], cfg["train"]
    frames = Path(d["frames_dir"])
    mk = lambda split, train: FaceFrameDataset(
        frames / split, d["image_size"], train=train,
        max_frames_per_video=d.get("frames_per_video_train") if train else None,
        max_frames_per_fake_video=d.get("frames_per_fake_video_train") if train else None)
    loader = lambda ds, shuffle: DataLoader(
        ds, batch_size=t["batch_size"], shuffle=shuffle, num_workers=t.get("num_workers", 2),
        pin_memory=True, drop_last=shuffle)

    out_dir = Path(cfg["output_dir"])
    device = pick_device()
    test_ds = mk("test", False)
    if not t.get("eval_only", False):
        train_ds, val_ds = mk("train", True), mk("val", False)
        print(f"frames: train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}")
        methods = {}
        for r in train_ds.rows:
            methods[r["method"]] = methods.get(r["method"], 0) + 1
        print("train frames per method:", methods)
        model = FrameDetector(cfg["model"]["backbone"], pretrained=cfg["model"].get("pretrained", True))
        fit(model, loader(train_ds, True), loader(val_ds, False), cfg, out_dir, group_val_by_key=True)
    model = FrameDetector(cfg["model"]["backbone"], pretrained=False)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    keys, probs, labels = predict(model.to(device), loader(test_ds, False), device)
    rep = video_report(keys, probs, labels)
    name = "test_metrics_per_video.json" if t.get("eval_only", False) else "test_metrics.json"
    (out_dir / name).write_text(json.dumps(rep, indent=2))
    print(f"TEST (video-level, {rep['n_videos']} videos):",
          json.dumps({k: round(v, 4) for k, v in rep["overall"].items()}))
    for m, d in rep.items():
        if m not in ("overall", "n_videos"):
            print(f"  real vs {m}: AUC {d['auc']}, EER {d['eer']} ({d['n_fake']} fake videos)")


if __name__ == "__main__":
    main()
