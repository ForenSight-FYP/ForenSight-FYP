"""Option B, step 3: the SBI face model on data that played no part in choosing it.

SBI was picked on Celeb-DF (8b), so Celeb-DF is no longer an unseen test for it. This runs it
once on:

* ``deepspeak``: the same 840 DeepSpeak v2 test clips as 7c/7d, from the **same frames** video v2
  used there (read from 7c's ``test.jsonl``), so the comparison with video v2 (AUC 0.719) is
  like for like. Thresholds for a 10% / 5% false-alarm target are set on the 300 **real**
  DeepSpeak train-identity clips from 7e (as in option A), never on the test clips; the report
  shows the false alarms and fakes caught they give on the test clips.
* ``ffpp``: the FF++ c23 official test split (140 real, 560 fake videos), the data SBI was
  trained around, as an in-domain check (video v2 scored AUC 0.988 there in training).

The SBI rule is fixed in advance: SBI's own crop, mean of frame scores (as in the SBI paper and
in 8b). Other variants are printed for reference only.

    python -m forensight.evaluation.sbi_unseen deepspeak --root /content/deepspeak_subset \\
        --calib-root /content/deepspeak_calib --details .../deepspeak_v2/details.csv \\
        --v2-scores .../runs/deepspeak_scores --sbi-weights .../FFc23.tar --out .../runs/deepspeak_sbi
    python -m forensight.evaluation.sbi_unseen ffpp --ffpp-root .../FaceForensics++ \\
        --sbi-weights .../FFc23.tar --out .../runs/ffpp_test_sbi
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from forensight.evaluation.celebdf_eval import _auc_eer, _load_done
from forensight.fusion.av_fusion import aggregate

PRIMARY = ("sbi_own_crop", "mean")
TARGETS = (0.10, 0.05)


def read_frames_at(path: str | Path, idxs: list[int] | None, num: int = 32) -> list[tuple[int, np.ndarray]]:
    """Decode only the wanted frames (grab() skips the rest cheaply). Without ``idxs``, the clip
    is counted first and ``num`` evenly spaced frames are taken, as video v2 did."""
    import cv2

    from forensight.data.video_preprocess import sample_frame_indices

    if idxs is None:
        cap = cv2.VideoCapture(str(path))
        total = 0
        while cap.grab():
            total += 1
        cap.release()
        idxs = sample_frame_indices(total, num)
    want, out = set(int(i) for i in idxs), []
    cap = cv2.VideoCapture(str(path))
    i = 0
    while want and cap.grab():
        if i in want:
            ok, fr = cap.retrieve()
            if ok:
                out.append((i, fr))
            want.discard(i)
        i += 1
    cap.release()
    return out


def _score_list(scorer, items: list[dict], out_jsonl: Path, tag: str, copy_local: bool = False) -> None:
    """``items``: dicts with file, path, label (+ anything to keep) and optional ``idxs``."""
    done = _load_done(out_jsonl)
    todo = [it for it in items if it["file"] not in done]
    print(f"[{tag}] {len(done)} done, {len(todo)} to score", flush=True)
    t0, errors = time.time(), 0
    tmp = Path(tempfile.mkdtemp(prefix="sbi_"))
    with out_jsonl.open("a") as f:
        for k, it in enumerate(todo, 1):
            rec = {key: v for key, v in it.items() if key not in ("path", "idxs")}
            try:
                path = Path(it["path"])
                if copy_local:  # reading frames straight off Drive is slow
                    shutil.copyfile(path, tmp / path.name)
                    path = tmp / path.name
                rec.update(scorer.score_frames(read_frames_at(path, it.get("idxs"))))
                if copy_local:
                    path.unlink(missing_ok=True)
            except Exception as e:
                errors += 1
                rec["error"] = f"{type(e).__name__}: {e}"
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if k % 25 == 0 or k == len(todo):
                per = (time.time() - t0) / k
                print(f"[{tag}] {k}/{len(todo)}  {per:.1f} s/clip  about {per * (len(todo) - k) / 60:.0f} min left"
                      f"  errors {errors}", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)


def _video_score(rec: dict, variant: str, how: str) -> float | None:
    s = rec.get(variant) if variant != "video_v2" else (rec.get("video") or {}).get("scores")
    return aggregate(s, how) if s else None


def _rates(real: np.ndarray, fake: np.ndarray, thr: float) -> dict:
    return {"threshold": round(float(thr), 4), "false_alarms": round(float((real >= thr).mean()), 4),
            "fakes_caught": round(float((fake >= thr).mean()), 4),
            "balanced_acc": round(float(((real < thr).mean() + (fake >= thr).mean()) / 2), 4)}


# ---------------- DeepSpeak ----------------
def summarise_deepspeak(v2: dict[str, dict], sbi: dict[str, dict], details: dict[str, dict],
                        calib: dict[str, dict] | None) -> dict:
    variants = {"video_v2 (max, as reported in 7d)": ("video_v2", "max"),
                "video_v2 (mean)": ("video_v2", "mean"),
                "SBI, own crop (mean): fixed rule": PRIMARY,
                "SBI, own crop (max)": ("sbi_own_crop", "max"),
                "SBI, our crop (mean)": ("sbi_our_crop", "mean")}
    files = [f for f in sbi if f in v2 and _video_score(v2[f], "video_v2", "max") is not None
             and _video_score(sbi[f], *PRIMARY) is not None]
    y = np.array([sbi[f]["label"] for f in files])
    group = np.array([details.get(f, {}).get("group", "real" if sbi[f]["label"] == 0 else "?") for f in files])
    out = {"clips_compared": len(files), "clips_in_test": len(sbi), "overall": {}, "by_kind": {}}
    for name, (var, how) in variants.items():
        src = v2 if var == "video_v2" else sbi
        s = np.array([_video_score(src[f], var, how) for f in files])
        out["overall"][name] = _auc_eer(y, s)
        out["by_kind"][name] = {g: _auc_eer(y[(group == "real") | (group == g)], s[(group == "real") | (group == g)])
                                ["auc"] for g in sorted(set(group) - {"real"})}
        if name.endswith("fixed rule") and calib:
            c = np.array([v for v in (_video_score(r, *PRIMARY) for r in calib.values()) if v is not None])
            out["calibration_clips"] = int(len(c))
            out["at_targets"] = {f"{int(t * 100)}%": _rates(s[y == 0], s[y == 1], np.quantile(c, 1 - t))
                                 for t in TARGETS} if len(c) else {}
            out["average_score"] = {"calib_real": round(float(c.mean()), 4) if len(c) else None,
                                    "test_real": round(float(s[y == 0].mean()), 4),
                                    "test_fake": round(float(s[y == 1].mean()), 4)}
    return out


def deepspeak_markdown(r: dict) -> str:
    def f(x):
        return "n/a" if x is None else f"{x:.4f}"

    L = ["# DeepSpeak v2 test (840 clips): SBI face model vs video v2", "",
         f"Clips compared: {r['clips_compared']} of {r['clips_in_test']} (same frames as 7c). "
         "SBI rule fixed in advance (own crop, mean of frames). Nothing fitted on these clips.", "",
         "| Video module | AUC | EER |", "|---|---|---|"]
    for k, t in r["overall"].items():
        L.append(f"| {k} | {f(t['auc'])} | {f(t['eer'])} |")
    kinds = list(next(iter(r["by_kind"].values())))
    L += ["", "## AUC by kind of fake (against the real clips)", "",
          "| Fakes | " + " | ".join(r["by_kind"]) + " |", "|---" * (len(r["by_kind"]) + 1) + "|"]
    for g in kinds:
        L.append(f"| {g} | " + " | ".join(f(r["by_kind"][k][g]) for k in r["by_kind"]) + " |")
    if r.get("at_targets"):
        a = r["average_score"]
        L += ["", f"## SBI (fixed rule) at thresholds set on {r['calibration_clips']} real DeepSpeak "
                  "train-identity clips (7e)", "",
              "| Target | threshold | false alarms (test real) | fakes caught | balanced acc. |",
              "|---|---|---|---|---|"]
        for t, v in r["at_targets"].items():
            L.append(f"| {t} | {f(v['threshold'])} | {f(v['false_alarms'])} | {f(v['fakes_caught'])} "
                     f"| {f(v['balanced_acc'])} |")
        L += ["", f"Average SBI score: calibration real {f(a['calib_real'])}, test real {f(a['test_real'])}, "
                  f"test fake {f(a['test_fake'])}."]
    L.append("")
    return "\n".join(L)


def run_deepspeak(args) -> None:
    from forensight.data.lavdf import MANIFEST, read_manifest
    from forensight.evaluation.sbi_compare import make_scorer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    v2 = {}
    for ln in (Path(args.v2_scores) / "test.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            if "error" not in rec:
                v2[rec["file"]] = rec
    with open(args.details, newline="", encoding="utf-8") as fh:
        details = {r["file"]: r for r in csv.DictReader(fh)}
    root = Path(args.root)
    test = [i for i in read_manifest(root / MANIFEST) if i.split == "test"]
    calib_items = []
    if args.calib_root:
        croot = Path(args.calib_root)
        calib_items = [{"file": i.file, "path": str(croot / i.file), "label": i.label}
                       for i in read_manifest(croot / MANIFEST) if i.split == "calib"]
    if not args.report_only:
        scorer = make_scorer(args.sbi_weights)
        items = [{"file": i.file, "path": str(root / i.file), "label": i.label,
                  "idxs": ((v2.get(i.file) or {}).get("video") or {}).get("frames")} for i in test]
        _score_list(scorer, items, out / "test.jsonl", "deepspeak test")
        if calib_items:
            _score_list(scorer, calib_items, out / "calib.jsonl", "deepspeak calib (real)")
    sbi = {k: v for k, v in _load_done(out / "test.jsonl").items() if "error" not in v}
    calib = {k: v for k, v in _load_done(out / "calib.jsonl").items() if "error" not in v} if calib_items else None
    res = summarise_deepspeak(v2, sbi, details, calib)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    md = deepspeak_markdown(res)
    (out / "results.md").write_text(md)
    print(md, flush=True)


# ---------------- FF++ test ----------------
def summarise_ffpp(recs: list[dict]) -> dict:
    recs = [r for r in recs if r.get("sbi_own_crop")]
    out = {"videos_scored": len(recs), "overall": {}, "by_method": {}}
    y = [r["label"] for r in recs]
    for var, how in (PRIMARY, ("sbi_own_crop", "max"), ("sbi_our_crop", "mean")):
        out["overall"][f"{var} ({how})"] = _auc_eer(y, [aggregate(r[var], how) for r in recs])
    for m in sorted({r["method"] for r in recs} - {"original"}):
        sub = [r for r in recs if r["method"] in ("original", m)]
        out["by_method"][m] = _auc_eer([r["label"] for r in sub], [aggregate(r["sbi_own_crop"], "mean") for r in sub])
    return out


def ffpp_markdown(r: dict) -> str:
    def f(x):
        return "n/a" if x is None else f"{x:.4f}"

    L = ["# FF++ c23 official test split: SBI face model (in-domain check)", "",
         f"Videos scored: {r['videos_scored']}. Video v2 on the same split (training pipeline): AUC 0.9883, "
         "EER 4.29%.", "", "| SBI variant | AUC | EER |", "|---|---|---|"]
    for k, t in r["overall"].items():
        L.append(f"| {k} | {f(t['auc'])} | {f(t['eer'])} |")
    L += ["", "| Real vs method (own crop, mean) | AUC | EER |", "|---|---|---|"]
    for k, t in r["by_method"].items():
        L.append(f"| {k} | {f(t['auc'])} | {f(t['eer'])} |")
    L.append("")
    return "\n".join(L)


def run_ffpp(args) -> None:
    from forensight.data.ffpp import build_index
    from forensight.evaluation.sbi_compare import make_scorer

    root = Path(args.ffpp_root)
    vids = [v for v in build_index(root, root / "splits", "test", check_exists=False) if v.path.exists()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = [{"file": str(v.path.relative_to(root)), "path": str(v.path), "label": v.label, "method": v.method}
             for v in vids]
    if not args.report_only:
        _score_list(make_scorer(args.sbi_weights), items, out / "test.jsonl", "ffpp test", copy_local=True)
    recs = [r for r in _load_done(out / "test.jsonl").values() if "error" not in r]
    res = summarise_ffpp(recs)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    md = ffpp_markdown(res)
    (out / "results.md").write_text(md)
    print(md, flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="SBI face model on DeepSpeak test and FF++ test.")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("deepspeak")
    d.add_argument("--root", required=True, help="restored DeepSpeak test subset (7c)")
    d.add_argument("--calib-root", default=None, help="restored real calibration clips (7e/7f)")
    d.add_argument("--details", required=True)
    d.add_argument("--v2-scores", required=True, help="7c score folder (holds test.jsonl)")
    d.add_argument("--sbi-weights", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--report-only", action="store_true")
    f = sub.add_parser("ffpp")
    f.add_argument("--ffpp-root", required=True)
    f.add_argument("--sbi-weights", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--report-only", action="store_true")
    args = p.parse_args(argv)
    (run_deepspeak if args.cmd == "deepspeak" else run_ffpp)(args)


if __name__ == "__main__":
    main()
