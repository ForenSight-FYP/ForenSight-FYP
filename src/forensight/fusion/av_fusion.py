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


COMBOS = (("video",), ("audio",), ("av",), ("video", "audio"), ("video", "av"), ("audio", "av"),
          ("video", "audio", "av"))


def _name(combo) -> str:
    return " + ".join({"av": "lip-sync"}.get(m, m) for m in combo)


def cv_predict(S: dict[str, np.ndarray], y: np.ndarray, combo, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold fused scores on dev, so the combination is judged on clips its fusion did not see."""
    from sklearn.model_selection import StratifiedKFold

    sub = {m: S[m] for m in combo}
    oof = np.full(len(y), np.nan)
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y):
        f = LateFusion().fit({m: v[tr] for m, v in sub.items()}, y[tr])
        oof[te] = f.predict({m: v[te] for m, v in sub.items()})
    return oof


def operating_points(p_dev, y_dev, p_test, y_test, cats, targets=(0.10, 0.05)) -> dict:
    """Thresholds set on dev *real* clips for a fixed false-alarm rate (e.g. 10%), then applied
    to test. For a tool people use, "how many fakes do we catch if only 1 in 10 real clips is
    flagged" is easier to read than the equal-error point."""
    real_dev = np.sort(p_dev[(y_dev == 0) & ~np.isnan(p_dev)])
    out = {}
    for t in targets:
        thr = float(np.quantile(real_dev, 1 - t)) if len(real_dev) else float("nan")
        flagged = p_test >= thr
        out[f"{t:.0%}"] = {
            "threshold_from_dev": round(thr, 4),
            "test_false_alarms": round(float(flagged[y_test == 0].mean()), 4),
            "test_fakes_caught": round(float(flagged[y_test == 1].mean()), 4),
            "by_category": {k: round(float(flagged[cats == k].mean()), 4) for k in CATEGORIES if (cats == k).any()},
        }
    return out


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

    # every combination of modules: judged on dev by 5-fold cross-validation, reported on test
    combos = {}
    for combo in COMBOS:
        oof = cv_predict(S_dev, y_dev, combo)
        fus = LateFusion().fit({m: S_dev[m] for m in combo}, y_dev)
        full = fus.models.get(tuple(combo))
        weights = dict(zip(combo, full.coef.round(3).tolist())) if full else {}
        combos[_name(combo)] = {
            "modules": list(combo), "fusion": fus, "oof": oof,
            "dev_cv_auc": _auc_eer(y_dev, oof)["auc"],
            # a module whose higher "fake" score pushes the verdict towards REAL is not trusted
            "weights": weights, "weights_ok": bool(full) and all(w >= 0 for w in weights.values()),
            "test": _auc_eer(y_test, fus.predict({m: S_test[m] for m in combo})),
        }
    ok = [k for k, c in combos.items() if c["weights_ok"]] or list(combos)
    chosen = max(ok, key=lambda k: (combos[k]["dev_cv_auc"] or -1, -len(combos[k]["modules"])))
    c = combos[chosen]
    c["fusion"].save(out_dir / "fusion.json")
    _, thr = eer(y_dev, c["oof"])  # threshold from out-of-fold dev scores, never from test
    p_test = c["fusion"].predict({m: S_test[m] for m in c["modules"]})

    cats = np.array([r["category"] for r in test])
    flagged = {k: round(float((p_test[cats == k] >= thr).mean()), 4) if (cats == k).any() else None
               for k in CATEGORIES}
    tm = threshold_metrics(y_test, p_test, thr).as_dict()
    specificity = 1.0 - (flagged["real"] or 0.0)
    prev = float(y_test.mean())
    results = {
        "n": {"train_real": len(train), "dev": len(dev), "test": len(test)},
        "test_share_fake": round(prev, 4),
        "aggregator_choice_on_dev": {"video": v_agg, "audio": a_agg, "video_table": v_table, "audio_table": a_table},
        "test_single_modules": {
            m: {"vs_overall_label": _auc_eer(y_test, S_test[m]),
                "vs_own_label": _auc_eer(_labels(test, OWN_LABEL[m]), S_test[m])}
            for m in ("video", "audio", "av")
        },
        "combinations": {k: {kk: v for kk, v in cc.items() if kk not in ("fusion", "oof")} for k, cc in combos.items()},
        "chosen_on_dev": chosen,
        "test_chosen": {**c["test"], "threshold_from_dev": round(thr, 4),
                        "accuracy": round(tm["accuracy"], 4), "precision": round(tm["precision"], 4),
                        "recall": round(tm["recall"], 4), "f1": round(tm["f1"], 4),
                        "specificity": round(specificity, 4),
                        "balanced_accuracy": round((tm["recall"] + specificity) / 2, 4),
                        "flagged_fake_by_category": flagged},
        "operating_points": operating_points(c["oof"], y_dev, p_test, y_test, cats),
        "baseline_always_fake": {"accuracy": round(prev, 4), "f1": round(2 * prev / (1 + prev), 4),
                                 "balanced_accuracy": 0.5},
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "results.md").write_text(to_markdown(results), encoding="utf-8")
    return results


def to_markdown(r: dict) -> str:
    def f(x):
        return "n/a" if x is None else f"{x:.4f}"

    agg = r["aggregator_choice_on_dev"]
    L = ["# LAV-DF results (Step 3)", "",
         f"Clips: train real {r['n']['train_real']}, dev {r['n']['dev']}, test {r['n']['test']} "
         f"({r['test_share_fake']:.0%} of test clips are fake). "
         f"Score rule chosen on dev: video = {agg['video']}, audio = {agg['audio']}.", "",
         "## Dev: per-frame/window aggregation (AUC against the module's own label)", "",
         "| Module | mean | max | top3 |", "|---|---|---|---|"]
    for m in ("video", "audio"):
        t = agg[f"{m}_table"]
        L.append(f"| {m} | " + " | ".join(f(t[h]["auc"]) for h in AGGREGATORS) + " |")
    L += ["", "## Test: single modules (raw scores, not flipped)", "",
          "| Module | AUC (fake overall) | EER | AUC (own label) | EER |", "|---|---|---|---|---|"]
    for m, d in r["test_single_modules"].items():
        a, b = d["vs_overall_label"], d["vs_own_label"]
        L.append(f"| {_name((m,))} | {f(a['auc'])} | {f(a['eer'])} | {f(b['auc'])} | {f(b['eer'])} |")
    L += ["", "## Module combinations (chosen on dev, reported on test)", "",
          "| Combination | Dev AUC (5-fold CV) | Weights all positive | Test AUC | Test EER |",
          "|---|---|---|---|---|"]
    for k, c in r["combinations"].items():
        mark = " **(chosen)**" if k == r["chosen_on_dev"] else ""
        w = "yes" if c["weights_ok"] else "no (" + ", ".join(f"{_name((m,))} {v:+.2f}" for m, v in c["weights"].items()
                                                             if v < 0) + ")"
        L.append(f"| {k}{mark} | {f(c['dev_cv_auc'])} | {w} | {f(c['test']['auc'])} | {f(c['test']['eer'])} |")
    t, b = r["test_chosen"], r["baseline_always_fake"]
    L += ["", f"## Chosen system on test: {r['chosen_on_dev']}", "",
          f"Threshold {t['threshold_from_dev']} (fixed on dev). "
          f"Balanced accuracy **{f(t['balanced_accuracy'])}** (fakes caught {f(t['recall'])}, "
          f"real clips passed {f(t['specificity'])}). Accuracy {f(t['accuracy'])}, precision {f(t['precision'])}, "
          f"F1 {f(t['f1'])}.", "",
          f"For comparison, answering FAKE for every clip gives accuracy {f(b['accuracy'])}, F1 {f(b['f1'])} and "
          f"balanced accuracy 0.5000, so use AUC, EER and balanced accuracy, not accuracy or F1.", "",
          "| Category | Share flagged FAKE |", "|---|---|"]
    for k in CATEGORIES:
        L.append(f"| {k}{' (false alarms)' if k == 'real' else ''} | {f(t['flagged_fake_by_category'][k])} |")
    ops = r.get("operating_points") or {}
    if ops:
        L += ["", "## Chosen system at a fixed false-alarm rate (threshold set on dev real clips)", "",
              "| Target false alarms | Threshold | Test false alarms | Test fakes caught | video_fake | audio_fake "
              "| both_fake |", "|---|---|---|---|---|---|---|"]
        for k, o in ops.items():
            b = o["by_category"]
            L.append(f"| {k} | {o['threshold_from_dev']} | {f(o['test_false_alarms'])} | {f(o['test_fakes_caught'])} "
                     f"| {f(b.get('video_fake'))} | {f(b.get('audio_fake'))} | {f(b.get('both_fake'))} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Fit lip-sync anomaly + fusion on LAV-DF dev, report on test.")
    p.add_argument("--scores", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    print(to_markdown(run(args.scores, args.out)))


if __name__ == "__main__":
    main()
