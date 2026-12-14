"""Option A: re-learn what *real* footage looks like on DeepSpeak, then re-test the 840 clips once.

On DeepSpeak the LAV-DF system flagged 71% of real clips. Two things may be wrong:
1. the lip-sync model's idea of "normal" was learned on LAV-DF's 224 px face crops, so real 720p
   webcam clips look unusual to it;
2. the thresholds were set on LAV-DF, where scores sit at a different level.

Both can be re-set from **real clips only**, from DeepSpeak's **train** identities (different people
from the 840 test clips), with **no fakes and no labels**: the same thing a user of the tool could do
with genuine footage from their own setting. The fusion weights and score rules stay LAV-DF's.

Four variants, so the two causes can be told apart:

=========  =================================  ======================================
variant    lip-sync "normal" learned on       thresholds set on
=========  =================================  ======================================
LAV-DF     LAV-DF train real (as in 7d)       LAV-DF dev real (as in 7d)
thr        LAV-DF train real                  DeepSpeak train real
normal     DeepSpeak train real               LAV-DF dev real
both       DeepSpeak train real               DeepSpeak train real
=========  =================================  ======================================

Thresholds are set for a target false-alarm rate (10% and 5%): the score that that share of the
calibration real clips exceed. An equal-error threshold would need fakes, which we do not use.

    python -m forensight.evaluation.deepspeak_calibrate --calib .../runs/deepspeak_calib_scores \\
        --scores .../runs/deepspeak_scores --details .../datasets/deepspeak_v2/details.csv \\
        --fusion .../runs/lavdf_fusion_v2 --out .../runs/deepspeak_calibrated
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from forensight.evaluation.deepspeak_eval import _flag_share, _fuse, _read_details
from forensight.fusion.av_fusion import SyncAnomaly, _auc_eer, _labels, load_scores, module_scores, sync_features
from forensight.fusion.late_fusion import LateFusion

TARGETS = ("10%", "5%")
VARIANTS = (("LAV-DF (as 7d)", "lavdf", "lavdf"), ("thresholds re-set", "lavdf", "ds"),
            ("normal re-learned", "ds", "lavdf"), ("both re-set", "ds", "ds"))


def _quantile_thresholds(p_real: np.ndarray) -> dict[str, float]:
    p = np.sort(p_real[~np.isnan(p_real)])
    if not len(p):
        raise ValueError("no fused scores on the calibration clips")
    return {t: float(np.quantile(p, 1 - int(t[:-1]) / 100)) for t in TARGETS}


def run(calib_dir: str | Path, scores_dir: str | Path, details_csv: str | Path, fusion_dir: str | Path,
        out_dir: str | Path, calib_split: str = "calib") -> dict:
    fusion_dir, out_dir = Path(fusion_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lav = json.loads((fusion_dir / "results.json").read_text(encoding="utf-8"))
    v_agg, a_agg = lav["aggregator_choice_on_dev"]["video"], lav["aggregator_choice_on_dev"]["audio"]
    chosen = lav["chosen_on_dev"]
    modules = lav["combinations"][chosen]["modules"]
    lav_thr = {k: v["threshold_from_dev"] for k, v in lav["operating_points"].items()}
    fusion = LateFusion.load(fusion_dir / "fusion.json")

    calib = load_scores(calib_dir, calib_split)
    if any(r["label"] != 0 for r in calib):
        raise ValueError("the calibration set must contain real clips only")
    test = load_scores(scores_dir, "test")
    details = _read_details(details_csv)
    calib_files = {r["file"] for r in calib}
    if calib_files & {r["file"] for r in test}:
        raise ValueError("calibration and test clips overlap")

    X_cal = np.stack([sync_features(r) for r in calib])
    anomaly = {"lavdf": SyncAnomaly.load(fusion_dir / "sync_anomaly.json"), "ds": SyncAnomaly().fit(X_cal)}
    anomaly["ds"].save(out_dir / "sync_anomaly_deepspeak_real.json")

    y = _labels(test)
    group = np.array([details[r["file"]]["group"] for r in test])
    real = group == "real"
    kinds = sorted(set(group) - {"real"})

    scored = {}
    for a in ("lavdf", "ds"):
        S = module_scores(test, anomaly[a], v_agg, a_agg)
        S["fused"] = _fuse(fusion, S, modules)
        S_cal = module_scores(calib, anomaly[a], v_agg, a_agg)
        S_cal["fused"] = _fuse(fusion, S_cal, modules)
        scored[a] = (S, S_cal)

    variants = {}
    for name, a, t in VARIANTS:
        S, S_cal = scored[a]
        thr = lav_thr if t == "lavdf" else _quantile_thresholds(S_cal["fused"])
        at = {}
        for k in TARGETS:
            fa, caught = _flag_share(S["fused"], real, thr[k]), _flag_share(S["fused"], ~real, thr[k])
            at[k] = {"threshold": round(thr[k], 4), "false_alarms": fa, "fakes_caught": caught,
                     "balanced_accuracy": round((caught + 1 - fa) / 2, 4) if None not in (fa, caught) else None,
                     "caught_by_kind": {g: _flag_share(S["fused"], group == g, thr[k]) for g in kinds}}
        variants[name] = {
            "normal_from": "DeepSpeak train real" if a == "ds" else "LAV-DF train real",
            "thresholds_from": "DeepSpeak train real" if t == "ds" else "LAV-DF dev real",
            "lip_sync": _auc_eer(y, S["av"]), "system": _auc_eer(y, S["fused"]),
            "lip_sync_by_kind": {g: _auc_eer(y[(group == g) | real], S["av"][(group == g) | real])["auc"]
                                 for g in kinds},
            "system_by_kind": {g: _auc_eer(y[(group == g) | real], S["fused"][(group == g) | real])["auc"]
                               for g in kinds},
            "at": at,
        }
    results = {
        "n": {"calib_real": len(calib), "calib_no_lipsync": int(np.isnan(X_cal).any(axis=1).sum()),
              "test": len(test), "test_real": int(real.sum())},
        "lavdf_system": {"chosen": chosen, "modules": modules},
        "variants": variants,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "results.md").write_text(to_markdown(results), encoding="utf-8")
    return results


def to_markdown(r: dict) -> str:
    def f(x):
        return "n/a" if x is None else f"{x:.3f}"

    n, v = r["n"], r["variants"]
    L = ["# DeepSpeak v2: lip-sync normal and thresholds re-set on real DeepSpeak footage (option A)", "",
         f"Calibration: {n['calib_real']} real clips from DeepSpeak **train** identities "
         f"({n['calib_no_lipsync']} without a lip-sync score); no fakes, no labels. "
         f"Test: the same {n['test']} clips as 7d ({n['test_real']} real). "
         f"System: **{r['lavdf_system']['chosen']}**, fusion weights and score rules from LAV-DF.", "",
         "## Summary", "",
         "| Variant | Lip-sync AUC | System AUC | 10% target: false alarms | fakes caught | balanced acc. "
         "| 5% target: false alarms | fakes caught | balanced acc. |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, x in v.items():
        a, b = x["at"]["10%"], x["at"]["5%"]
        L.append(f"| {name} | {f(x['lip_sync']['auc'])} | {f(x['system']['auc'])} | {f(a['false_alarms'])} | "
                 f"{f(a['fakes_caught'])} | {f(a['balanced_accuracy'])} | {f(b['false_alarms'])} | "
                 f"{f(b['fakes_caught'])} | {f(b['balanced_accuracy'])} |")
    L += ["", "A well-calibrated threshold should give false alarms close to its target (10% or 5%).", "",
          "## AUC by kind of fake (against the real clips)", "",
          "| Fakes | lip-sync (LAV-DF normal) | lip-sync (DeepSpeak normal) | system (LAV-DF normal) "
          "| system (DeepSpeak normal) |", "|---|---|---|---|---|"]
    base, new = v["LAV-DF (as 7d)"], v["both re-set"]
    for g in base["lip_sync_by_kind"]:
        L.append(f"| {g} | {f(base['lip_sync_by_kind'][g])} | {f(new['lip_sync_by_kind'][g])} | "
                 f"{f(base['system_by_kind'][g])} | {f(new['system_by_kind'][g])} |")
    L += ["", "## Share of each kind caught at the 10% target", "",
          "| Fakes | " + " | ".join(v) + " |", "|---|" + "---|" * len(v)]
    for g in base["lip_sync_by_kind"]:
        L.append(f"| {g} | " + " | ".join(f(x["at"]["10%"]["caught_by_kind"][g]) for x in v.values()) + " |")
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Option A: re-set lip-sync normal and thresholds on real DeepSpeak clips.")
    p.add_argument("--calib", required=True, help="score folder of the calibration real clips (calib.jsonl)")
    p.add_argument("--scores", required=True, help="score folder of the 840 test clips (test.jsonl)")
    p.add_argument("--details", required=True)
    p.add_argument("--fusion", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    print(to_markdown(run(args.calib, args.scores, args.details, args.fusion, args.out)))


if __name__ == "__main__":
    main()
