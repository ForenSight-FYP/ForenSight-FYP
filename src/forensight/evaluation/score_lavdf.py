"""Product Step 3, part 1: score the LAV-DF subset with all three modules.

For every clip in the subset manifest we keep the *detailed* scores, not just one number:

- video: EfficientNet-B4 fake score for each of ``num_frames`` evenly spaced face frames
- audio: AASIST fake score for 4 s windows every 1 s (start time of each window kept)
- sync:  SyncNet offset / confidence / min distance plus the per-frame confidence curve

so that step 2 (forensight.fusion.av_fusion) can compare ways of turning them into one score
per clip (mean, max, top-3), fit the lip-sync anomaly detector and the fusion, and so the
report can show a timeline. The ``train`` split (real clips only) gets SyncNet only.

Results go to ``<out>/<split>.jsonl`` (one JSON object per clip). The run is resumable: it
works on a local copy, copies it to Drive every ``save_every`` clips, and skips clips that
are already in the file. A clip that fails is recorded with an ``error`` and skipped.

    python -m forensight.evaluation.score_lavdf --root /content/lavdf_subset \
        --out /content/drive/MyDrive/forensight/runs/lavdf_scores \
        --video-checkpoint /content/drive/MyDrive/forensight/runs/video_effnet_b4_v2/best.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from forensight.data.lavdf import MANIFEST, read_manifest

AUDIO_HOP_S = 1.0  # finer than the 2 s used for whole files: LAV-DF fakes last about 1 s


def read_all_frames(path: str | Path) -> tuple[list[np.ndarray], float]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, float(fps)


def to_25fps(frames: list[np.ndarray], fps: float) -> list[np.ndarray]:
    if not frames or abs(fps - 25.0) < 0.5:
        return frames
    n = int(round(len(frames) * 25.0 / fps))
    idx = np.minimum((np.arange(n) * fps / 25.0).round().astype(int), len(frames) - 1)
    return [frames[i] for i in idx]


def window_starts(n_samples: int, win: int, hop: int) -> list[int]:
    """Start sample of each window, matching audio_preprocess.segments."""
    if n_samples <= win:
        return [0]
    starts = list(range(0, n_samples - win + 1, hop))
    if starts[-1] + win < n_samples:
        starts.append(n_samples - win)
    return starts


def pad_frame(frame: np.ndarray, pad: float) -> np.ndarray:
    """Add a black border of ``pad`` x the frame size on every side. Used to test whether
    tight 224x224 face clips (LAV-DF) are framed differently from FF++ training crops."""
    import cv2

    if pad <= 0:
        return frame
    h, w = frame.shape[:2]
    py, px = int(round(h * pad)), int(round(w * pad))
    return cv2.copyMakeBorder(frame, py, py, px, px, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def video_frame_scores(analyser, frames: list[np.ndarray], num_frames: int = 32, pad: float = 0.0,
                       already_sampled: bool = False) -> dict | None:
    """Fake score for each of ``num_frames`` evenly spaced face frames (the video module)."""
    import torch

    from forensight.data.video_preprocess import sample_frame_indices
    from forensight.inference import _sigmoid, prepare_face

    a = analyser
    if a.video_model is None or not frames:
        return None
    picks = range(len(frames)) if already_sampled else sample_frame_indices(len(frames), num_frames)
    faces, idxs = [], []
    for i in picks:
        face = a.cropper.crop(pad_frame(frames[i], pad), size=a.image_size)
        if face is not None:
            faces.append(prepare_face(face, a.image_size))
            idxs.append(int(i))
    if not faces:
        return None
    out = []
    with torch.no_grad():
        for i in range(0, len(faces), a.batch_size):
            x = torch.from_numpy(np.stack(faces[i:i + a.batch_size])).to(a.device)
            out.append(_sigmoid(a.video_model(x).float().cpu().numpy()))
    return {"frames": idxs, "scores": np.round(np.concatenate(out), 4).tolist()}


class LavdfScorer:
    def __init__(self, video_checkpoint=None, syncnet_weights="third_party/syncnet/syncnet_v2.model",
                 aasist_dir="third_party/aasist", num_frames: int = 32, device=None,
                 analyser=None, sync=None):
        if analyser is None:
            from forensight.inference import Analyser

            analyser = Analyser(video_checkpoint, aasist_dir=aasist_dir, num_frames=num_frames, device=device)
        self.analyser, self._sync, self.num_frames = analyser, sync, num_frames
        self._sync_args = (syncnet_weights, device)

    @property
    def sync(self):
        """SyncNet is loaded on first use, so a video-only re-score (--reuse) does not need it."""
        if self._sync is None:
            from forensight.models.syncnet import SyncScorer

            self._sync = SyncScorer(self._sync_args[0], device=self._sync_args[1])
        return self._sync

    def _video(self, frames: list[np.ndarray]) -> dict | None:
        return video_frame_scores(self.analyser, frames, self.num_frames)

    def _audio(self, wav: np.ndarray) -> dict | None:
        import torch

        from forensight.data.audio_preprocess import NUM_SAMPLES, SAMPLE_RATE, pad_or_crop
        from forensight.inference import _sigmoid

        a = self.analyser
        if a.audio_model is None or len(wav) < SAMPLE_RATE // 2:
            return None
        hop = int(AUDIO_HOP_S * SAMPLE_RATE)
        starts = window_starts(len(wav), NUM_SAMPLES, hop)
        wins = np.stack([pad_or_crop(wav[s:s + NUM_SAMPLES], NUM_SAMPLES) for s in starts])
        out = []
        with torch.no_grad():
            for i in range(0, len(wins), a.batch_size):
                x = torch.from_numpy(wins[i:i + a.batch_size]).float().to(a.device)
                out.append(_sigmoid(a.audio_model(x).float().cpu().numpy()))
        return {"starts_s": [round(s / SAMPLE_RATE, 3) for s in starts], "win_s": round(NUM_SAMPLES / SAMPLE_RATE, 3),
                "scores": np.round(np.concatenate(out), 4).tolist()}

    def score_clip(self, path: str | Path, modules=("video", "audio", "sync")) -> dict:
        from forensight.data.audio_preprocess import load_audio
        from forensight.models.syncnet import face_track

        rec: dict = {"video": None, "audio": None, "sync": None, "notes": []}
        frames, fps = read_all_frames(path)
        rec["n_frames"], rec["fps"] = len(frames), round(fps, 3)
        wav = None
        if "audio" in modules or "sync" in modules:
            try:
                wav = load_audio(path)
            except Exception:
                rec["notes"].append("no readable audio track")
        if "video" in modules:
            rec["video"] = self._video(frames)
        if "audio" in modules and wav is not None:
            rec["audio"] = self._audio(wav)
        if "sync" in modules and wav is not None:
            faces = face_track(to_25fps(frames, fps), getattr(self.analyser, "cropper", None))
            rec["sync"] = None if faces is None else self.sync.score(faces, wav)
        return rec


def _load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            done.add(json.loads(line)["file"])
        except (json.JSONDecodeError, KeyError):
            continue  # a half-written last line after a disconnect
    return done


def score_subset(scorer: LavdfScorer, root: str | Path, out_dir: str | Path, splits=("train", "dev", "test"),
                 local_dir: str | Path = "/content/lavdf_scores", save_every: int = 50,
                 limit: int | None = None, reuse_dir: str | Path | None = None) -> dict:
    """``reuse_dir``: an earlier score folder. Only the video module is re-scored (e.g. after
    retraining the video model); audio and lip-sync results are copied from it unchanged."""
    root, out_dir, local = Path(root), Path(out_dir), Path(local_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    items = read_manifest(root / MANIFEST)
    summary = {}
    for split in splits:
        todo = [i for i in items if i.split == split][:limit]
        drive_f, local_f = out_dir / f"{split}.jsonl", local / f"{split}.jsonl"
        if drive_f.exists() and (not local_f.exists() or drive_f.stat().st_size > local_f.stat().st_size):
            shutil.copy2(drive_f, local_f)
        # keep only complete lines (a disconnect can leave half a line at the end)
        if local_f.exists():
            good = [ln for ln in local_f.read_text(encoding="utf-8").splitlines() if ln.strip().endswith("}")]
            local_f.write_text("".join(ln + "\n" for ln in good), encoding="utf-8")
        done = _load_done(local_f)
        left = [i for i in todo if i.file not in done]
        modules = ("sync",) if split == "train" else ("video", "audio", "sync")
        old = {}
        if reuse_dir is not None:
            for ln in (Path(reuse_dir) / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if "error" not in r:
                        old[r["file"]] = r
            modules = () if split == "train" else ("video",)
        print(f"[{split}] {len(todo) - len(left)} done, {len(left)} to score ({', '.join(modules) or 'copied'})",
              flush=True)
        t0, n_err = time.time(), 0
        with open(local_f, "a", encoding="utf-8") as f:
            for k, item in enumerate(left, 1):
                base = {"file": item.file, "split": item.split, "category": item.category, "label": item.label,
                        "video_label": item.video_label, "audio_label": item.audio_label,
                        "fake_periods": item.fake_periods, "duration": item.duration}
                try:
                    if item.file in old:
                        rec = dict(old[item.file])
                        if modules:
                            rec["video"] = scorer.score_clip(root / item.file, modules)["video"]
                        base.update(rec)
                    else:
                        base.update(scorer.score_clip(root / item.file, ("sync",) if split == "train"
                                                      else ("video", "audio", "sync")))
                except Exception as e:  # one bad clip must not stop a multi-hour run
                    base["error"] = f"{type(e).__name__}: {e}"
                    n_err += 1
                f.write(json.dumps(base) + "\n")
                if k % save_every == 0 or k == len(left):
                    f.flush()
                    shutil.copy2(local_f, drive_f)
                    rate = (time.time() - t0) / k
                    mins = rate * (len(left) - k) / 60
                    print(f"[{split}] {k}/{len(left)}  {rate:.1f} s/clip  about {mins:.0f} min left  errors {n_err}",
                          flush=True)
        summary[split] = {"scored": len(todo), "errors_this_run": n_err}
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Score the LAV-DF subset with video, audio and lip-sync modules.")
    p.add_argument("--root", default="/content/lavdf_subset")
    p.add_argument("--out", required=True)
    p.add_argument("--video-checkpoint", required=True)
    p.add_argument("--syncnet", default="third_party/syncnet/syncnet_v2.model")
    p.add_argument("--aasist-dir", default="third_party/aasist")
    p.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    p.add_argument("--num-frames", type=int, default=32)
    p.add_argument("--limit", type=int, default=None, help="only the first N clips per split (smoke test)")
    p.add_argument("--local", default="/content/lavdf_scores")
    p.add_argument("--reuse", default=None,
                   help="earlier score folder: re-score only the video module, copy audio and lip-sync from it")
    args = p.parse_args(argv)
    scorer = LavdfScorer(args.video_checkpoint, args.syncnet, args.aasist_dir, args.num_frames)
    summary = score_subset(scorer, args.root, args.out, args.splits, args.local, limit=args.limit,
                           reuse_dir=args.reuse)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
