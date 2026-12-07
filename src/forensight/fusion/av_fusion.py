"""Product Step 3, part 2: lip-sync anomaly detector + late fusion, fitted and tested on LAV-DF.

Input: the score files from forensight.evaluation.score_lavdf (train/dev/test .jsonl).

1. Lip-sync anomaly detector (``SyncAnomaly``). A few numbers per clip come from SyncNet's
   output (overall confidence, offset, distance, and the lowest / 10th-percentile points of
   the per-frame confidence curve). We learn what *real* clips look like from the train split
   (real clips only, never a fake) and score a new clip by how far it is from that (Mahalanobis
   distance with a shrunk covariance). This follows the idea of Feng et al. (CVPR 2023):
   learn audio-visual synchrony from real videos only and flag anything unusual, so it does
   not depend on the deepfake method seen in training.

2. One score per clip for video and audio. The per-frame / per-window scores are turned into
   one number by mean, max or top-3 mean. The rule is chosen on **dev** (by AUC against that
   module's own label: video_label for video, audio_label for audio), never on test.

3. Late fusion (``LateFusion``, logistic regression on the three module scores) is fitted on dev
   against the overall label (fake if video or audio was changed). The decision threshold is
   the dev EER threshold. Everything is then reported once on **test**.

    python -m forensight.fusion.av_fusion --scores .../runs/lavdf_scores --out .../runs/lavdf_fusion
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from forensight.evaluation.metrics import auc, eer, threshold_metrics
from forensight.fusion.late_fusion import LateFusion

CATEGORIES = ("real", "video_fake", "audio_fake", "both_fake")
AGGREGATORS = ("mean", "max", "top3")
OWN_LABEL = {"video": "video_label", "audio": "audio_label", "av": "label"}
SYNC_FEATURES = ("conf", "abs_offset", "min_dist", "fconf_min", "fconf_p10", "fconf_mean", "fconf0_min",
                 "fconf0_mean")


def aggregate(scores, how: str) -> float:
    s = np.asarray(scores, dtype=float)
    if s.size == 0:
        return float("nan")
    if how == "mean":
        return float(s.mean())
    if how == "max":
        return float(s.max())
    if how == "top3":
        return float(np.sort(s)[-3:].mean())
    raise ValueError(how)


def load_scores(scores_dir: str | Path, split: str) -> list[dict]:
    path = Path(scores_dir) / f"{split}.jsonl"
    recs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            recs.append(json.loads(line))
    return [r for r in recs if "error" not in r]


def sync_features(rec: dict) -> np.ndarray:
    s = rec.get("sync")
    if not s or not s.get("fconf"):
        return np.full(len(SYNC_FEATURES), np.nan)
    f, f0 = np.asarray(s["fconf"], float), np.asarray(s.get("fconf0") or s["fconf"], float)
    return np.array([s["conf"], abs(s["offset"]), s["min_dist"], f.min(), np.percentile(f, 10), f.mean(),
                     f0.min(), f0.mean()], dtype=float)


class SyncAnomaly:
    """Distance from 'normal' (real) lip-sync. Score in (0, 1): d2 / (d2 + k), monotone in d2."""

    def fit(self, X: np.ndarray) -> SyncAnomaly:
        from sklearn.covariance import LedoitWolf

        X = X[~np.isnan(X).any(axis=1)]
        if len(X) < 2 * X.shape[1]:
            raise ValueError(f"need more real clips to fit the lip-sync model (got {len(X)})")
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0) + 1e-6
        Z = (X - self.mean_) / self.scale_
        self.precision_ = LedoitWolf().fit(Z).precision_
        return self

    def distance2(self, X: np.ndarray) -> np.ndarray:
        Z = (np.atleast_2d(X) - self.mean_) / self.scale_
        return np.einsum("ij,jk,ik->i", Z, self.precision_, Z)

    def score(self, X: np.ndarray) -> np.ndarray:
        d2 = self.distance2(X)
        return d2 / (d2 + len(self.mean_))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"features": list(SYNC_FEATURES), "mean": self.mean_.tolist(),
                                          "scale": self.scale_.tolist(), "precision": self.precision_.tolist()}))

    @classmethod
    def load(cls, path: str | Path) -> SyncAnomaly:
        d = json.loads(Path(path).read_text())
        obj = cls()
        obj.mean_, obj.scale_, obj.precision_ = (np.array(d[k]) for k in ("mean", "scale", "precision"))
        return obj


def module_scores(recs: list[dict], anomaly: SyncAnomaly, video_agg: str, audio_agg: str) -> dict[str, np.ndarray]:
    nan = float("nan")
    video = np.array([aggregate(r["video"]["scores"], video_agg) if r.get("video") else nan for r in recs])
    audio = np.array([aggregate(r["audio"]["scores"], audio_agg) if r.get("audio") else nan for r in recs])
    X = np.stack([sync_features(r) for r in recs])
    av = np.full(len(recs), nan)
    ok = ~np.isnan(X).any(axis=1)
    if ok.any():
        av[ok] = anomaly.score(X[ok])
    return {"video": video, "audio": audio, "av": av}


def _labels(recs, key="label") -> np.ndarray:
    return np.array([int(r[key]) for r in recs])


def _auc_eer(y, s) -> dict:
    m = ~np.isnan(s)
    y, s = y[m], s[m]
    if len(np.unique(y)) < 2:
        return {"auc": None, "eer": None, "n": int(m.sum())}
    return {"auc": round(auc(y, s), 4), "eer": round(eer(y, s)[0], 4), "n": int(m.sum())}


def choose_aggregator(recs, module: str, label_key: str) -> tuple[str, dict]:
    y = _labels(recs, label_key)
    table = {}
    for how in AGGREGATORS:
        s = np.array([aggregate(r[module]["scores"], how) if r.get(module) else np.nan for r in recs])
        table[how] = _auc_eer(y, s)
    best = max(AGGREGATORS, key=lambda h: table[h]["auc"] or -1)
    return best, table


def run(scores_dir: str | Path, out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train = [r for r in load_scores(scores_dir, "train") if r["label"] == 0]
    dev, test = load_scores(scores_dir, "dev"), load_scores(scores_dir, "test")

    anomaly = SyncAnomaly().fit(np.stack([sync_features(r) for r in train]))
    anomaly.save(out_dir / "sync_anomaly.json")

    v_agg, v_table = choose_aggregator(dev, "video", "video_label")
    a_agg, a_table = choose_aggregator(dev, "audio", "audio_label")
    S_dev = module_scores(dev, anomaly, v_agg, a_agg)
    S_test = module_scores(test, anomaly, v_agg, a_agg)
    y_dev, y_test = _labels(dev), _labels(test)

    fusion = LateFusion().fit(S_dev, y_dev)
    fusion.save(out_dir / "fusion.json")
    p_dev, p_test = fusion.predict(S_dev), fusion.predict(S_test)
    _, thr = eer(y_dev, p_dev)

    # ablation: same fusion without the lip-sync module
    va = {k: S_dev[k] for k in ("video", "audio")}
    fusion_va = LateFusion().fit(va, y_dev)
    p_test_va = fusion_va.predict({k: S_test[k] for k in ("video", "audio")})
    _, thr_va = eer(y_dev, fusion_va.predict(va))

    cats = np.array([r["category"] for r in test])

    def per_category(p, t):
        return {c: round(float((p[cats == c] >= t).mean()), 4) if (cats == c).any() else None for c in CATEGORIES}

    tm = threshold_metrics(y_test, p_test, thr).as_dict()
    results = {
        "n": {"train_real": len(train), "dev": len(dev), "test": len(test)},
        "aggregator_choice_on_dev": {"video": v_agg, "audio": a_agg, "video_table": v_table, "audio_table": a_table},
        "test_single_modules": {
            m: {"vs_overall_label": _auc_eer(y_test, S_test[m]),
                "vs_own_label": _auc_eer(_labels(test, OWN_LABEL[m]), S_test[m])}
            for m in ("video", "audio", "av")
        },
        "test_fusion": {**_auc_eer(y_test, p_test), "threshold_from_dev": round(thr, 4),
                        "accuracy": round(tm["accuracy"], 4), "precision": round(tm["precision"], 4),
                        "recall": round(tm["recall"], 4), "f1": round(tm["f1"], 4),
                        "flagged_fake_by_category": per_category(p_test, thr)},
        "test_fusion_without_lipsync": {**_auc_eer(y_test, p_test_va),
                                        "flagged_fake_by_category": per_category(p_test_va, thr_va)},
        "fusion_weights": {",".join(k): {"coef": m.coef.round(3).tolist(), "intercept": round(m.intercept, 3)}
                           for k, m in fusion.models.items()},
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "results.md").write_text(to_markdown(results), encoding="utf-8")
    return results


def to_markdown(r: dict) -> str:
    def f(x):
        return "n/a" if x is None else f"{x:.4f}"

    L = ["# LAV-DF results (Step 3)", "",
         f"Clips: train real {r['n']['train_real']}, dev {r['n']['dev']}, test {r['n']['test']}. "
         f"Score rule chosen on dev: video = {r['aggregator_choice_on_dev']['video']}, "
         f"audio = {r['aggregator_choice_on_dev']['audio']}.", "",
         "## Dev: per-frame/window aggregation (AUC against the module's own label)", "",
         "| Module | mean | max | top3 |", "|---|---|---|---|"]
    for m in ("video", "audio"):
        t = r["aggregator_choice_on_dev"][f"{m}_table"]
        L.append(f"| {m} | " + " | ".join(f(t[h]["auc"]) for h in AGGREGATORS) + " |")
    L += ["", "## Test: single modules", "", "| Module | AUC (fake overall) | EER | AUC (own label) | EER |",
          "|---|---|---|---|---|"]
    for m, d in r["test_single_modules"].items():
        a, b = d["vs_overall_label"], d["vs_own_label"]
        L.append(f"| {m} | {f(a['auc'])} | {f(a['eer'])} | {f(b['auc'])} | {f(b['eer'])} |")
    tf, tv = r["test_fusion"], r["test_fusion_without_lipsync"]
    L += ["", "## Test: fusion", "", "| System | AUC | EER |", "|---|---|---|",
          f"| video + audio + lip-sync | {f(tf['auc'])} | {f(tf['eer'])} |",
          f"| video + audio only | {f(tv['auc'])} | {f(tv['eer'])} |", "",
          f"At the dev threshold {tf['threshold_from_dev']}: accuracy {f(tf['accuracy'])}, "
          f"precision {f(tf['precision'])}, recall {f(tf['recall'])}, F1 {f(tf['f1'])}.", "",
          "Share of test clips flagged FAKE (real = false alarms):", "",
          "| Category | with lip-sync | without |", "|---|---|---|"]
    for c in CATEGORIES:
        L.append(f"| {c} | {f(tf['flagged_fake_by_category'][c])} | {f(tv['flagged_fake_by_category'][c])} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Fit lip-sync anomaly + fusion on LAV-DF dev, report on test.")
    p.add_argument("--scores", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    print(to_markdown(run(args.scores, args.out)))


if __name__ == "__main__":
    main()
