"""Celeb-DF v2 baseline for the video module (option B, step 1).

Scores the 518 videos of the official Celeb-DF v2 test list (``List_of_testing_videos.txt``)
with the video model and reports AUC and EER. Nothing is fitted or chosen here: the model was
trained on FF++ c23 only, so this is the standard "trained on FF++, tested on Celeb-DF"
cross-dataset test and can be compared with published numbers.

Frames and face crops go through the same code path as LAV-DF and DeepSpeak
(``score_lavdf.video_frame_scores``): 32 evenly spaced frames, one face crop each.

Two ways of turning frame scores into one video score are reported, both fixed in advance:
* ``max``: the system's rule (chosen on LAV-DF dev, used on DeepSpeak);
* ``mean``: the average of frame scores, which is what most papers report, so use it when
  comparing with published numbers.
Frame-level AUC (every frame labelled with its video's label) is also given, as some papers
report that instead.

The official list uses label 1 = real, 0 = fake. Here, as everywhere in ForenSight,
1 = fake. The label is taken from the folder name and checked against the list.

Resumable: each scored video is appended to ``<out>/scores.jsonl`` straight away; run the
command again after a disconnect and it carries on.

    python -m forensight.evaluation.celebdf_eval \
        --root /content/drive/MyDrive/forensight/datasets/Celeb-DF \
        --video-checkpoint .../runs/video_effnet_b4_v2/best.pt \
        --out .../runs/celebdf_video_v2
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from forensight.evaluation.metrics import auc, eer
from forensight.fusion.av_fusion import AGGREGATORS, aggregate

LIST_NAME = "List_of_testing_videos.txt"
FAKE_DIR = "Celeb-synthesis"
REAL_DIRS = ("Celeb-real", "YouTube-real")


@dataclass
class Item:
    rel: str  # path relative to the dataset root, e.g. "Celeb-synthesis/id0_id16_0000.mp4"
    label: int  # 1 = fake, 0 = real
    source: str  # top folder: Celeb-real / YouTube-real / Celeb-synthesis


def find_root(root: str | Path) -> Path:
    """Folder that holds the official list (the list's paths are relative to it)."""
    root = Path(root)
    if (root / LIST_NAME).exists():
        return root
    hits = sorted(root.rglob(LIST_NAME))
    if not hits:
        raise FileNotFoundError(f"{LIST_NAME} not found under {root}")
    return hits[0].parent


def read_test_list(path: str | Path) -> list[Item]:
    items = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        official, rel = line.split(maxsplit=1)
        source = rel.split("/")[0]
        if source not in (FAKE_DIR, *REAL_DIRS):
            raise ValueError(f"unexpected folder in test list: {rel}")
        label = 1 if source == FAKE_DIR else 0
        if int(official) != 1 - label:  # official: 1 = real
            raise ValueError(f"label in list does not match folder: {line}")
        items.append(Item(rel, label, source))
    return items


def _load_done(path: Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["file"]] = rec
    return done


def score_videos(analyser, root: Path, items: list[Item], out_jsonl: Path, num_frames: int = 32,
                 log=print) -> None:
    from forensight.data.video_preprocess import read_frames
    from forensight.evaluation.score_lavdf import video_frame_scores

    done = _load_done(out_jsonl)
    todo = [it for it in items if it.rel not in done]
    log(f"[celebdf] {len(done)} done, {len(todo)} to score")
    t0, errors = time.time(), 0
    tmp = Path(tempfile.mkdtemp(prefix="celebdf_"))
    with out_jsonl.open("a") as f:
        for k, it in enumerate(todo, 1):
            rec = {"file": it.rel, "label": it.label, "source": it.source, "frames": [], "scores": []}
            try:
                local = tmp / Path(it.rel).name  # copy off Drive first: seeking on Drive is slow
                shutil.copyfile(root / it.rel, local)
                frames = [fr for _, fr in read_frames(local, num_frames)]
                local.unlink(missing_ok=True)
                r = video_frame_scores(analyser, frames, num_frames, already_sampled=True)
                if r:
                    rec.update(r)
            except Exception as e:  # keep going; the record says what went wrong
                errors += 1
                rec["error"] = f"{type(e).__name__}: {e}"
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if k % 25 == 0 or k == len(todo):
                per = (time.time() - t0) / k
                log(f"[celebdf] {k}/{len(todo)}  {per:.1f} s/video  about {per * (len(todo) - k) / 60:.0f} min left"
                    f"  errors {errors}")
    shutil.rmtree(tmp, ignore_errors=True)


def _auc_eer(y, s) -> dict:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    if len(np.unique(y)) < 2:
        return {"n": int(len(y)), "auc": None, "eer": None}
    return {"n": int(len(y)), "auc": round(auc(y, s), 4), "eer": round(eer(y, s)[0], 4)}


def summarise(recs: list[dict]) -> dict:
    scored = [r for r in recs if r.get("scores")]
    out = {
        "videos_in_list": len(recs),
        "videos_scored": len(scored),
        "no_face_or_error": [r["file"] for r in recs if not r.get("scores")],
        "count": {src: sum(r["source"] == src for r in scored) for src in (*REAL_DIRS, FAKE_DIR)},
    }
    y = [r["label"] for r in scored]
    for how in AGGREGATORS:
        out[f"video_{how}"] = _auc_eer(y, [aggregate(r["scores"], how) for r in scored])
    out["frame_level"] = _auc_eer([r["label"] for r in scored for _ in r["scores"]],
                                  [s for r in scored for s in r["scores"]])
    for real_src in REAL_DIRS:  # each kind of real footage against all fakes
        sub = [r for r in scored if r["source"] in (real_src, FAKE_DIR)]
        out[f"{real_src}_vs_fake"] = {how: _auc_eer([r["label"] for r in sub],
                                                    [aggregate(r["scores"], how) for r in sub])
                                      for how in ("mean", "max")}
    for lab, name in ((0, "real"), (1, "fake")):
        m = [aggregate(r["scores"], "mean") for r in scored if r["label"] == lab]
        out[f"average_score_{name}"] = round(float(np.mean(m)), 4) if m else None
    return out


def to_markdown(r: dict) -> str:
    def f(x):
        return "n/a" if x is None else f"{x:.4f}"

    c = r["count"]
    L = ["# Celeb-DF v2 test set: video module (trained on FF++ c23 only)", "",
         f"Official test list: {r['videos_in_list']} videos. Scored: {r['videos_scored']} "
         f"(Celeb-real {c['Celeb-real']}, YouTube-real {c['YouTube-real']}, Celeb-synthesis {c['Celeb-synthesis']}). "
         f"No face found or error: {len(r['no_face_or_error'])}.", "",
         "| Video score | AUC | EER |", "|---|---|---|"]
    names = {"video_mean": "mean of 32 frames (compare with papers)", "video_max": "max of 32 frames (system rule)",
             "video_top3": "mean of top 3 frames", "frame_level": "frame level (each frame on its own)"}
    for k, name in names.items():
        L.append(f"| {name} | {f(r[k]['auc'])} | {f(r[k]['eer'])} |")
    L += ["", "| Real footage vs all fakes | AUC (mean) | AUC (max) |", "|---|---|---|"]
    for real_src in REAL_DIRS:
        t = r[f"{real_src}_vs_fake"]
        L.append(f"| {real_src} | {f(t['mean']['auc'])} | {f(t['max']['auc'])} |")
    L += ["", f"Average video score (mean of frames): real {f(r['average_score_real'])}, "
              f"fake {f(r['average_score_fake'])}.", ""]
    if r["no_face_or_error"]:
        missing = r["no_face_or_error"]
        L += ["Not scored: " + ", ".join(missing[:20]) + (" ..." if len(missing) > 20 else ""), ""]
    return "\n".join(L)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Celeb-DF v2 test-set baseline for the video module.")
    p.add_argument("--root", required=True, help="Celeb-DF folder (the one holding List_of_testing_videos.txt, "
                                                 "or a folder above it)")
    p.add_argument("--video-checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num-frames", type=int, default=32)
    p.add_argument("--report-only", action="store_true", help="only rebuild the results from scores.jsonl")
    args = p.parse_args(argv)

    root = find_root(args.root)
    items = read_test_list(root / LIST_NAME)
    missing = [it.rel for it in items if not (root / it.rel).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} test videos missing under {root}, e.g. {missing[:3]}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / "scores.jsonl"
    if not args.report_only:
        from forensight.inference import Analyser

        analyser = Analyser(args.video_checkpoint, use_audio=False, num_frames=args.num_frames)
        score_videos(analyser, root, items, jsonl, args.num_frames)
    done = _load_done(jsonl)
    recs = [done[it.rel] for it in items if it.rel in done]
    if len(recs) < len(items):
        print(f"WARNING: only {len(recs)} of {len(items)} videos scored so far; run again to finish")
    res = summarise(recs)
    res["checkpoint"] = args.video_checkpoint
    (out / "results.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (out / "results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
