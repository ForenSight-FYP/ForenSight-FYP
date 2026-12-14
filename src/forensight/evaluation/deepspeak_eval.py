"""Product Step 7: DeepSpeak v2 results with the system fitted on LAV-DF. Nothing is refitted.

Inputs:
- ``runs/deepspeak_scores/test.jsonl`` from 7c (``score_lavdf`` on the DeepSpeak subset)
- ``datasets/deepspeak_v2/details.csv`` from 7b (kind of fake, engine, face-swap variant, voice)
- ``runs/lavdf_fusion_v2/`` from 6c: the score rules, lip-sync anomaly model, fusion weights and
  thresholds, all chosen on LAV-DF dev. They are applied to DeepSpeak exactly as saved, so this
  is a true unseen test: no DeepSpeak clip influenced any choice.

Reports, all as AUC / EER (threshold-free) and as the share flagged FAKE at LAV-DF's thresholds:
1. each module and the chosen system on the whole subset;
2. each kind of fake against the real clips (face swap, lip sync, avatar; real or AI voice);
3. each generator against the real clips (e.g. the four face-swap variants).

    python -m forensight.evaluation.deepspeak_eval --scores .../runs/deepspeak_scores \\
        --details .../datasets/deepspeak_v2/details.csv --fusion .../runs/lavdf_fusion_v2 \\
        --out .../runs/deepspeak_eval
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from forensight.fusion.av_fusion import OWN_LABEL, SyncAnomaly, _auc_eer, _labels, load_scores, module_scores
from forensight.fusion.late_fusion import LateFusion

MODULES = ("video", "audio", "av")
NAMES = {"video": "video", "audio": "audio", "av": "lip-sync", "fused": "chosen system"}


def _read_details(path: str | Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["file"]: r for r in csv.DictReader(f)}


def _fuse(fusion: LateFusion, S: dict[str, np.ndarray], modules: list[str]) -> np.ndarray:
    """Fused probability per clip; NaN when none of the chosen modules has a score."""
    out = np.full(len(next(iter(S.values()))), np.nan)
    for i in range(len(out)):
        try:
            out[i] = fusion.predict_one({m: float(S[m][i]) for m in modules})["probability"]
        except ValueError:
            pass
    return out


def _flag_share(p: np.ndarray, mask: np.ndarray, thr: float) -> float | None:
    m = mask & ~np.isnan(p)
    return round(float((p[m] >= thr).mean()), 4) if m.any() else None


def run(scores_dir: str | Path, details_csv: str | Path, fusion_dir: str | Path, out_dir: str | Path) -> dict:
    fusion_dir, out_dir = Path(fusion_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lav = json.loads((fusion_dir / "results.json").read_text(encoding="utf-8"))
    v_agg, a_agg = lav["aggregator_choice_on_dev"]["video"], lav["aggregator_choice_on_dev"]["audio"]
    chosen = lav["chosen_on_dev"]
    modules = lav["combinations"][chosen]["modules"]
    thr = lav["test_chosen"]["threshold_from_dev"]
    op_thr = {k: v["threshold_from_dev"] for k, v in (lav.get("operating_points") or {}).items()}
    anomaly = SyncAnomaly.load(fusion_dir / "sync_anomaly.json")
    fusion = LateFusion.load(fusion_dir / "fusion.json")

    path = Path(scores_dir) / "test.jsonl"
    n_lines = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    recs = load_scores(scores_dir, "test")
    details = _read_details(details_csv)
    missing = [r["file"] for r in recs if r["file"] not in details]
    if missing:
        raise ValueError(f"{len(missing)} scored clips are not in details.csv, e.g. {missing[:3]}")

    S = module_scores(recs, anomaly, v_agg, a_agg)
    S["fused"] = _fuse(fusion, S, modules)
    y = _labels(recs)
    group = np.array([details[r["file"]]["group"] for r in recs])
    gen = np.array([details[r["file"]].get("engine", "") + (f"/{v}" if (v := details[r["file"]].get("variant")) else "")
                    for r in recs])
    real = group == "real"

    def vs_real(mask: np.ndarray) -> dict:
        m = mask | real
        yy = y[m]
        row = {k: _auc_eer(yy, S[k][m]) for k in (*MODULES, "fused")}
        row["n_fake"] = int(mask.sum())
        row["flagged_fake"] = _flag_share(S["fused"], mask, thr)
        row["flagged_fake_at"] = {k: _flag_share(S["fused"], mask, t) for k, t in op_thr.items()}
        return row

    groups = sorted(set(group) - {"real"})
    gens = sorted({(g, e) for g, e in zip(group, gen) if g != "real"})
    results = {
        "lavdf_system": {"chosen": chosen, "modules": modules, "video_rule": v_agg, "audio_rule": a_agg,
                         "threshold": thr, "operating_point_thresholds": op_thr},
        "n": {"scored": len(recs), "errors": n_lines - len(recs), "real": int(real.sum()),
              "fake": int((~real).sum()),
              "no_score": {NAMES[k]: int(np.isnan(S[k]).sum()) for k in (*MODULES, "fused")}},
        "overall": {
            **{NAMES[k]: {"vs_overall_label": _auc_eer(y, S[k]),
                          "vs_own_label": _auc_eer(_labels(recs, OWN_LABEL[k]), S[k])} for k in MODULES},
            "chosen system": {**_auc_eer(y, S["fused"]),
                              "false_alarms": _flag_share(S["fused"], real, thr),
                              "fakes_caught": _flag_share(S["fused"], ~real, thr),
                              "at": {k: {"false_alarms": _flag_share(S["fused"], real, t),
                                         "fakes_caught": _flag_share(S["fused"], ~real, t)}
                                     for k, t in op_thr.items()}},
        },
        "by_kind": {g: vs_real(group == g) for g in groups},
        "by_generator": {f"{g} | {e}": vs_real((group == g) & (gen == e)) for g, e in gens},
    }
    c = results["overall"]["chosen system"]
    if c["false_alarms"] is not None and c["fakes_caught"] is not None:
        c["balanced_accuracy"] = round((c["fakes_caught"] + 1 - c["false_alarms"]) / 2, 4)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "results.md").write_text(to_markdown(results), encoding="utf-8")
    return results


def to_markdown(r: dict) -> str:
    def f(x):
        return "n/a" if x is None else f"{x:.3f}"

    sysd, n, o = r["lavdf_system"], r["n"], r["overall"]
    c = o["chosen system"]
    L = ["# DeepSpeak v2 results (system fitted on LAV-DF, nothing refitted)", "",
         f"Clips scored: {n['scored']} ({n['real']} real, {n['fake']} fake); {n['errors']} could not be read. "
         f"Missing scores: " + ", ".join(f"{k} {v}" for k, v in n["no_score"].items()) + ".", "",
         f"System from LAV-DF: **{sysd['chosen']}**, video rule {sysd['video_rule']}, audio rule {sysd['audio_rule']}, "
         f"threshold {sysd['threshold']} (LAV-DF dev EER point).", "",
         "## Whole subset", "",
         "| Module | AUC (fake overall) | EER | AUC (own label) | EER |", "|---|---|---|---|---|"]
    for k in ("video", "audio", "lip-sync"):
        a, b = o[k]["vs_overall_label"], o[k]["vs_own_label"]
        L.append(f"| {k} | {f(a['auc'])} | {f(a['eer'])} | {f(b['auc'])} | {f(b['eer'])} |")
    L.append(f"| **{sysd['chosen']} (chosen system)** | **{f(c['auc'])}** | **{f(c['eer'])}** | | |")
    L += ["", f"At the LAV-DF threshold: fakes caught {f(c['fakes_caught'])}, real clips flagged (false alarms) "
              f"{f(c['false_alarms'])}, balanced accuracy {f(c.get('balanced_accuracy'))}."]
    for k, v in c["at"].items():
        L.append(f"At LAV-DF's {k} false-alarm threshold: false alarms {f(v['false_alarms'])}, "
                 f"fakes caught {f(v['fakes_caught'])}.")

    def table(title, rows):
        out = ["", f"## {title}", "",
               "AUC of each kind against the real clips. Flagged = share called FAKE at the LAV-DF threshold.", "",
               "| Fakes | n | video | audio | lip-sync | chosen system | flagged |", "|---|---|---|---|---|---|---|"]
        for name, row in rows.items():
            out.append(f"| {name} | {row['n_fake']} | " + " | ".join(f(row[k]["auc"]) for k in (*MODULES, "fused"))
                       + f" | {f(row['flagged_fake'])} |")
        return out

    L += table("By kind of fake", r["by_kind"])
    L += table("By generator", r["by_generator"])
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="DeepSpeak v2 results with the LAV-DF-fitted system.")
    p.add_argument("--scores", required=True)
    p.add_argument("--details", required=True)
    p.add_argument("--fusion", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    print(to_markdown(run(args.scores, args.details, args.fusion, args.out)))


if __name__ == "__main__":
    main()
