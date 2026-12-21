"""Precision, recall, F1 and confusion matrices for every module and the chosen system (supervisor item 1).

Nothing is scored or refitted: this reads the score files that already exist and applies the
thresholds that were already fixed on data other than the test set.

Four settings, each with one row per module (video, audio, lip-sync) and one for the chosen system:

========================  ===========================  ==================================================
setting                   test data                    threshold fixed on
========================  ===========================  ==================================================
LAV-DF, EER point         LAV-DF test (6c)             LAV-DF dev, equal-error point
LAV-DF, 10% target        LAV-DF test (6c)             LAV-DF dev real clips, 10% false alarms
DeepSpeak, cross-dataset  DeepSpeak test, 840 (7d)     LAV-DF dev, equal-error point (nothing from
                                                       DeepSpeak)
DeepSpeak, adapted        DeepSpeak test, 840 (7g)     300 real DeepSpeak train-identity clips, 10%
                                                       false alarms; lip-sync "normal" re-learned on them
========================  ===========================  ==================================================

The system rows reproduce the earlier results (6c chosen system and operating point, 7d, 7g "both
re-set"), so the new numbers are the module rows and the full confusion matrices.

A fake is the positive class: TP = fake called FAKE, FN = fake called REAL (missed), FP = real
called FAKE (false alarm), TN = real called REAL.

    python -m forensight.evaluation.threshold_report --lavdf-scores .../runs/lavdf_scores_v2 \\
        --fusion .../runs/lavdf_fusion_v2 --ds-scores .../runs/deepspeak_scores \\
        --ds-calib .../runs/deepspeak_calib_scores --out .../runs/threshold_metrics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from forensight.evaluation.deepspeak_eval import _fuse
from forensight.evaluation.metrics import auc, eer, threshold_metrics
from forensight.fusion.av_fusion import SyncAnomaly, _labels, load_scores, module_scores, sync_features
from forensight.fusion.late_fusion import LateFusion

ROWS = ("video", "audio", "av", "fused")
NAMES = {"video": "video", "audio": "audio", "av": "lip-sync", "fused": "chosen system"}
TARGET = 0.10

SETTINGS = {
    "lavdf_eer": ("LAV-DF test, threshold at the dev equal-error point",
                  "LAV-DF dev (equal-error point)"),
    "lavdf_10": ("LAV-DF test, threshold for 10% false alarms on dev real clips",
                 "LAV-DF dev real clips (10% false alarms)"),
    "ds_cross": ("DeepSpeak test, cross-dataset: LAV-DF thresholds, nothing from DeepSpeak",
                 "LAV-DF dev (equal-error point)"),
    "ds_adapted": ("DeepSpeak test, adapted: thresholds and lip-sync normal from 300 real DeepSpeak "
                   "train-identity clips", "300 real DeepSpeak train-identity clips (10% false alarms)"),
}


def _eer_threshold(y: np.ndarray, s: np.ndarray) -> float:
    m = ~np.isnan(s)
    return eer(y[m], s[m])[1]


def _quantile_threshold(s_real: np.ndarray, target: float = TARGET) -> float:
    s = s_real[~np.isnan(s_real)]
    if not len(s):
        raise ValueError("no scores on the real clips used to set the threshold")
    return float(np.quantile(s, 1 - target))


def metrics_row(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    """Confusion matrix and threshold metrics on the clips that have a score."""
    m = ~np.isnan(s)
    y, s = y[m], s[m]
    t = threshold_metrics(y, s, thr)
    spec = 1.0 - t.fpr
    row = {"n": int(m.sum()), "n_fake": int(y.sum()), "n_real": int((y == 0).sum()), "threshold": round(thr, 4),
           "tp": t.tp, "fn": t.fn, "fp": t.fp, "tn": t.tn,
           "precision": round(t.precision, 4), "recall": round(t.recall, 4), "specificity": round(spec, 4),
           "f1": round(t.f1, 4), "accuracy": round(t.accuracy, 4),
           "balanced_accuracy": round((t.recall + spec) / 2, 4),
           "auc": round(auc(y, s), 4) if len(np.unique(y)) == 2 else None}
    return row


def always_fake(y: np.ndarray) -> dict:
    """What answering FAKE for every clip scores: the reason F1 and accuracy mislead here."""
    p = float(y.mean())
    return {"share_fake": round(p, 4), "precision": round(p, 4), "recall": 1.0, "f1": round(2 * p / (1 + p), 4),
            "accuracy": round(p, 4), "balanced_accuracy": 0.5}


def _scores(recs: list[dict], anomaly: SyncAnomaly, fusion: LateFusion, v_agg: str, a_agg: str,
            modules: list[str]) -> dict[str, np.ndarray]:
    S = module_scores(recs, anomaly, v_agg, a_agg)
    S["fused"] = _fuse(fusion, S, modules)
    return S


def run(lavdf_scores: str | Path, fusion_dir: str | Path, out_dir: str | Path, ds_scores: str | Path | None = None,
        ds_calib: str | Path | None = None) -> dict:
    fusion_dir, out_dir = Path(fusion_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lav = json.loads((fusion_dir / "results.json").read_text(encoding="utf-8"))
    v_agg, a_agg = lav["aggregator_choice_on_dev"]["video"], lav["aggregator_choice_on_dev"]["audio"]
    chosen = lav["chosen_on_dev"]
    modules = lav["combinations"][chosen]["modules"]
    anomaly = SyncAnomaly.load(fusion_dir / "sync_anomaly.json")
    fusion = LateFusion.load(fusion_dir / "fusion.json")

    dev, test = load_scores(lavdf_scores, "dev"), load_scores(lavdf_scores, "test")
    S_dev, S_test = (_scores(r, anomaly, fusion, v_agg, a_agg, modules) for r in (dev, test))
    y_dev, y_test = _labels(dev), _labels(test)

    # Thresholds fixed on LAV-DF dev. For the system, reuse the ones 6c saved (set on out-of-fold dev
    # scores), so these rows match 6c exactly; for each module, the same rules on its dev scores.
    thr_eer = {k: _eer_threshold(y_dev, S_dev[k]) for k in ("video", "audio", "av")}
    thr_eer["fused"] = float(lav["test_chosen"]["threshold_from_dev"])
    thr_10 = {k: _quantile_threshold(S_dev[k][y_dev == 0]) for k in ("video", "audio", "av")}
    thr_10["fused"] = float(lav["operating_points"]["10%"]["threshold_from_dev"])

    settings = {
        "lavdf_eer": {k: metrics_row(y_test, S_test[k], thr_eer[k]) for k in ROWS},
        "lavdf_10": {k: metrics_row(y_test, S_test[k], thr_10[k]) for k in ROWS},
    }
    baselines = {"lavdf": always_fake(y_test)}
    n = {"lavdf_dev": len(dev), "lavdf_test": len(test)}

    if ds_scores:
        ds = load_scores(ds_scores, "test")
        y_ds = _labels(ds)
        S_ds = _scores(ds, anomaly, fusion, v_agg, a_agg, modules)
        settings["ds_cross"] = {k: metrics_row(y_ds, S_ds[k], thr_eer[k]) for k in ROWS}
        baselines["deepspeak"] = always_fake(y_ds)
        n["deepspeak_test"] = len(ds)
        if ds_calib:
            calib = load_scores(ds_calib, "calib")
            if any(r["label"] != 0 for r in calib):
                raise ValueError("the calibration set must contain real clips only")
            if {r["file"] for r in calib} & {r["file"] for r in ds}:
                raise ValueError("calibration and test clips overlap")
            ds_anomaly = SyncAnomaly().fit(np.stack([sync_features(r) for r in calib]))
            S_cal = _scores(calib, ds_anomaly, fusion, v_agg, a_agg, modules)
            S_ad = _scores(ds, ds_anomaly, fusion, v_agg, a_agg, modules)
            settings["ds_adapted"] = {k: metrics_row(y_ds, S_ad[k], _quantile_threshold(S_cal[k])) for k in ROWS}
            n["deepspeak_calib_real"] = len(calib)

    results = {"system": {"chosen": chosen, "modules": modules, "video_rule": v_agg, "audio_rule": a_agg},
               "n": n, "settings": settings, "always_fake": baselines}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "results.md").write_text(to_markdown(results), encoding="utf-8")
    try:
        plot_confusion(results, out_dir / "confusion_matrices.png")
    except ImportError:  # matplotlib is optional outside Colab
        pass
    return results


def plot_confusion(r: dict, path: str | Path) -> None:
    """One 2x2 confusion matrix of the chosen system per setting, for the report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = list(r["settings"])
    fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.6), squeeze=False)
    for ax, k in zip(axes[0], keys):
        c = r["settings"][k]["fused"]
        cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({share[i, j]:.0%})", ha="center", va="center",
                        color="white" if share[i, j] > 0.6 else "black", fontsize=10)
        ax.set_xticks([0, 1], ["REAL", "FAKE"])
        ax.set_yticks([0, 1], ["real", "fake"])
        ax.set_xlabel("system says")
        ax.set_ylabel("true label")
        ax.set_title(PLOT_TITLES[k], fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


PLOT_TITLES = {"lavdf_eer": "LAV-DF test\ndev equal-error threshold", "lavdf_10": "LAV-DF test\n10% false-alarm target",
               "ds_cross": "DeepSpeak test, cross-dataset\nLAV-DF threshold",
               "ds_adapted": "DeepSpeak test, adapted\n10% target from DeepSpeak real"}


def to_markdown(r: dict) -> str:
    def f(x):
        return "n/a" if x is None else f"{x:.3f}"

    s = r["system"]
    L = ["# Precision, recall, F1 and confusion matrices (every module and the chosen system)", "",
         f"Chosen system: **{s['chosen']}** (video rule {s['video_rule']}, audio rule {s['audio_rule']}). "
         "Fake = positive class. TP = fake caught, FN = fake missed, FP = real clip flagged (false alarm), "
         "TN = real clip passed. Every threshold was fixed before looking at the test clips; the source is "
         "given under each table. Clips without a score for a module are left out of that row (n).", ""]
    for k, rows in r["settings"].items():
        title, source = SETTINGS[k]
        L += [f"## {title}", "",
              "| Module | n | TP | FN | FP | TN | Precision | Recall | Specificity | F1 | Accuracy "
              "| Balanced acc. | AUC |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in ROWS:
            x = rows[m]
            name = f"**{NAMES[m]}**" if m == "fused" else NAMES[m]
            L.append(f"| {name} | {x['n']} | {x['tp']} | {x['fn']} | {x['fp']} | {x['tn']} | {f(x['precision'])} | "
                     f"{f(x['recall'])} | {f(x['specificity'])} | {f(x['f1'])} | {f(x['accuracy'])} | "
                     f"{f(x['balanced_accuracy'])} | {f(x['auc'])} |")
        b = r["always_fake"]["deepspeak" if k.startswith("ds") else "lavdf"]
        L += ["", f"Thresholds from: {source}. Answering FAKE for every clip would give precision {f(b['precision'])}, "
                  f"recall 1.000, F1 {f(b['f1'])}, accuracy {f(b['accuracy'])}, balanced accuracy 0.500 "
                  f"({b['share_fake']:.0%} of these test clips are fake).", ""]
        c = rows["fused"]
        L += ["Confusion matrix, chosen system:", "",
              "| | says REAL | says FAKE |", "|---|---|---|",
              f"| **real** ({c['n_real']}) | {c['tn']} | {c['fp']} |",
              f"| **fake** ({c['n_fake']}) | {c['fn']} | {c['tp']} |", ""]
    L += ["## Why AUC and EER are the main metrics", "",
          "- **They do not depend on a threshold.** Precision, recall, F1 and accuracy change with the "
          "threshold (compare the EER-point and 10%-target tables above). AUC and EER summarise every "
          "threshold at once, so results can be compared across models and papers.",
          "- **They do not depend on the share of fakes.** Most test clips are fake (see the always-FAKE line "
          "under each table), so a detector that calls everything FAKE already gets a high F1, accuracy and "
          "precision. AUC, EER and balanced accuracy give that detector 0.5 / 50% / 0.5.",
          "- **They are the field's standard.** AUC is the usual metric for video deepfake detection "
          "(FaceForensics++, Celeb-DF, LAV-DF papers); EER is the official ASVspoof metric for audio.",
          "- Precision, recall, F1 and the confusion matrix are still reported at fixed thresholds, because "
          "they show what a user of the tool would see: how many fakes are missed and how many real clips "
          "are flagged.", ""]
    return "\n".join(L)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Precision / recall / F1 / confusion matrices for each module and the "
                                            "chosen system, at thresholds fixed before testing.")
    p.add_argument("--lavdf-scores", required=True, help="LAV-DF score folder with dev.jsonl and test.jsonl (6b)")
    p.add_argument("--fusion", required=True, help="the 6c output folder (results.json, fusion.json, ...)")
    p.add_argument("--ds-scores", help="DeepSpeak score folder with test.jsonl (7c)")
    p.add_argument("--ds-calib", help="DeepSpeak calibration score folder with calib.jsonl (7f)")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    print(to_markdown(run(args.lavdf_scores, args.fusion, args.out, args.ds_scores, args.ds_calib)))


if __name__ == "__main__":
    main()
