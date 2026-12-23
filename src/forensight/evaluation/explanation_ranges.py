"""What is normal in real clips, and do fakes really fall outside it? (evidence for the explanation page)

An explanation such as "lips and voice are 0.32 s apart" only means something next to the normal range,
and it is only evidence if fakes leave that range more often than real clips do. This measures both:

1. **Normal range** from the LAV-DF *train* clips, which are all real: the limit that 95% of them stay inside.
2. **Does it help?** on LAV-DF *dev*: how often real clips and fakes fall outside the limit, and the AUC.

The LAV-DF test split is never read. Lip-sync values come from the saved scores (6b); only the pitch is
measured from the clips (Praat, CPU).

The verdict rule was fixed before any dev result was seen:

- KEEP: the AUC's 95% interval is above 0.5, and fakes fall outside at least twice as often as real clips
- WEAK: the interval is above 0.5, but fakes do not fall outside twice as often
- DROP: the interval includes 0.5 (no better than guessing) or is below it

    python -m forensight.evaluation.explanation_ranges --scores .../runs/lavdf_scores_v2 \\
        --root /content/lavdf_subset --out .../runs/explanation_ranges
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from forensight.data.audio_preprocess import SAMPLE_RATE, load_audio
from forensight.evaluation.metrics import auc
from forensight.fusion.av_fusion import load_scores

SEED = 42
FRAME_S = 0.04  # SyncNet works at 25 fps, so one frame of offset is 0.04 s
VOICE_FAKES = ("audio_fake", "both_fake")
ALL_FAKES = ("video_fake", *VOICE_FAKES)


@dataclass(frozen=True)
class Check:
    key: str
    name: str
    unit: str
    unusual: str  # "high" or "low": the side that would be suspicious
    fakes: tuple[str, ...]  # the fakes this check should catch


CHECKS = (
    Check("lip_gap_s", "Gap between lips and voice", "s", "high", ALL_FAKES),
    Check("lip_match", "Lip-sync match, whole clip", "", "low", ALL_FAKES),
    Check("lip_match_weakest", "Lip-sync match, weakest moment", "", "low", ALL_FAKES),
    Check("pitch_whole", "Pitch movement, whole clip", "semitones", "low", VOICE_FAKES),
    Check("pitch_part", "Pitch movement, changed part only", "semitones", "low", VOICE_FAKES),
)


def lip_values(rec: dict) -> dict[str, float]:
    s = rec.get("sync")
    if not s:
        return {"lip_gap_s": np.nan, "lip_match": np.nan, "lip_match_weakest": np.nan}
    return {"lip_gap_s": abs(s["offset"]) * FRAME_S, "lip_match": s["conf"],
            "lip_match_weakest": min(s["fconf"]) if s.get("fconf") else np.nan}


def pitch_track(wav: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    """Times (s) and pitch in semitones every 10 ms; NaN where there is no voice."""
    import parselmouth  # praat-parselmouth: only needed here

    p = parselmouth.Sound(np.asarray(wav, dtype=np.float64), sr).to_pitch_ac(
        time_step=0.01, pitch_floor=75, pitch_ceiling=500)
    hz = p.selected_array["frequency"]
    semitones = np.full(len(hz), np.nan)
    semitones[hz > 0] = 12 * np.log2(hz[hz > 0] / 100.0)
    return p.xs(), semitones


def pitch_movement(semitones: np.ndarray, min_frames: int) -> float:
    """Semitones between the low (10%) and high (90%) end of the pitch. Small = flat voice."""
    v = semitones[~np.isnan(semitones)]
    if len(v) < min_frames:
        return float("nan")
    lo, hi = np.percentile(v, [10, 90])
    return float(hi - lo)


def longest_period(rec: dict) -> tuple[float, float] | None:
    periods = [p for p in rec.get("fake_periods") or [] if len(p) == 2]
    return tuple(max(periods, key=lambda p: p[1] - p[0])) if periods else None


def pitch_values(rec: dict, wav: np.ndarray, part_len: float, part_pos: float) -> dict[str, float]:
    """``part``: the changed words of a voice fake, or a random piece of a real clip of a matching
    length (short pieces always move less, so the lengths must match for a fair comparison)."""
    out = {"pitch_whole": np.nan, "pitch_part": np.nan}
    if len(wav) < SAMPLE_RATE // 5:
        return out
    t, st = pitch_track(wav)
    out["pitch_whole"] = pitch_movement(st, 50)  # at least 0.5 s of voice
    if rec["category"] == "real" and np.isfinite(part_len):
        start = part_pos * max(0.0, float(t[-1]) - part_len)
        part = (start, start + part_len)
    else:
        part = longest_period(rec) if rec["category"] in VOICE_FAKES else None
    if part is not None:
        out["pitch_part"] = pitch_movement(st[(t >= part[0]) & (t <= part[1])], 15)  # at least 0.15 s of voice
    return out


def measure(recs: list[dict], root: str | Path, loader: Callable = load_audio, workers: int | None = None,
            seed: int = SEED) -> tuple[list[dict], list[str]]:
    """One row per clip with every value in CHECKS. A clip whose sound cannot be read keeps its lip values."""
    rng = np.random.default_rng(seed)
    lengths = [b - a for r in recs if r["category"] in VOICE_FAKES and (p := longest_period(r)) for a, b in [p]]
    part_len = rng.choice(lengths, len(recs)) if lengths else np.full(len(recs), np.nan)
    part_pos = rng.random(len(recs))

    def one(i: int) -> tuple[dict, str | None]:
        r = recs[i]
        row = {"file": r["file"], "split": r["split"], "category": r["category"], **lip_values(r)}
        try:
            wav = loader(Path(root) / r["file"])
            return {**row, **pitch_values(r, wav, float(part_len[i]), float(part_pos[i]))}, None
        except ImportError:
            raise
        except Exception as e:  # one bad clip must not stop the run
            return {**row, "pitch_whole": np.nan, "pitch_part": np.nan}, f"{r['file']}: {type(e).__name__}: {e}"

    rows, errors, t0 = [], [], time.time()
    with ThreadPoolExecutor(workers or os.cpu_count() or 2) as ex:
        for k, (row, err) in enumerate(ex.map(one, range(len(recs))), 1):
            rows.append(row)
            if err:
                errors.append(err)
            if k % 250 == 0 or k == len(recs):
                left = (time.time() - t0) / k * (len(recs) - k) / 60
                print(f"pitch {k}/{len(recs)}  about {left:.0f} min left  unreadable {len(errors)}", flush=True)
    return rows, errors


def _column(rows: list[dict], key: str, split: str, cats: tuple[str, ...]) -> np.ndarray:
    v = np.array([r[key] for r in rows if r["split"] == split and r["category"] in cats], dtype=float)
    return v[np.isfinite(v)]


def judge(check: Check, normal: np.ndarray, real: np.ndarray, fake: np.ndarray, n_boot: int = 1000,
          seed: int = SEED) -> dict:
    """``normal``: real train clips (set the limit); ``real`` and ``fake``: dev clips (test it)."""
    sign = 1.0 if check.unusual == "high" else -1.0
    limit = float(np.percentile(normal, 95 if check.unusual == "high" else 5))

    def outside(v):
        return float(np.mean(sign * v > sign * limit + 1e-9))

    def score(r, f):
        return auc(np.r_[np.zeros(len(r)), np.ones(len(f))], sign * np.r_[r, f])

    rng = np.random.default_rng(seed)
    boot = [score(rng.choice(real, len(real)), rng.choice(fake, len(fake))) for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    r_out, f_out = outside(real), outside(fake)
    better = lo > 0.5
    twice = f_out >= 2 * max(r_out, 1 / len(real))
    return {"key": check.key, "name": check.name, "unit": check.unit, "unusual": check.unusual,
            "typical_real": float(np.median(normal)), "limit": limit, "real_outside": r_out, "fake_outside": f_out,
            "auc": score(real, fake), "auc_low": float(lo), "auc_high": float(hi), "n_normal": len(normal),
            "n_real": len(real), "n_fake": len(fake),
            "verdict": "KEEP" if better and twice else "WEAK" if better else "DROP"}


def second_normal(recs: list[dict]) -> dict[str, dict]:
    """The same lip-sync limits on real clips from another dataset, to show whether 'normal' carries over."""
    vals = [lip_values(r) for r in recs if r["category"] == "real"]
    out = {}
    for c in CHECKS:
        if c.key.startswith("lip"):
            v = np.array([x[c.key] for x in vals], dtype=float)
            v = v[np.isfinite(v)]
            if len(v):
                out[c.key] = {"typical_real": float(np.median(v)), "n": len(v),
                              "limit": float(np.percentile(v, 95 if c.unusual == "high" else 5))}
    return out


def run(scores_dir: str | Path, root: str | Path, out_dir: str | Path, ds_calib: str | Path | None = None,
        loader: Callable = load_audio, workers: int | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = load_scores(scores_dir, "train") + load_scores(scores_dir, "dev")
    if any(r["category"] != "real" for r in recs if r["split"] == "train"):
        raise ValueError("the train split must hold real clips only: it sets the normal range")
    rows, errors = measure(recs, root, loader, workers)
    with open(out / "per_clip.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    checks, skipped = [], []
    for c in CHECKS:
        normal = _column(rows, c.key, "train", ("real",))
        real, fake = _column(rows, c.key, "dev", ("real",)), _column(rows, c.key, "dev", c.fakes)
        if min(len(normal), len(real), len(fake)) < 10:
            skipped.append(c.name)
            continue
        checks.append(judge(c, normal, real, fake))
    result = {"checks": checks, "skipped": skipped, "unreadable": errors,
              "second_dataset": second_normal(load_scores(ds_calib, "calib")) if ds_calib else {}}
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "results.md").write_text(to_markdown(result), encoding="utf-8")
    _plot(rows, checks, out / "ranges.png")
    return result


def _limit(unusual: str, value: float, unit: str) -> str:
    return f"{'up to' if unusual == 'high' else 'at least'} {value:.2f}{' ' + unit if unit else ''}"


def to_markdown(r: dict) -> str:
    L = ["# Explanation page: what is normal in real clips, and does it help?", "",
         "Normal range: real LAV-DF train clips. Tested on LAV-DF dev. The test split was not used.", "",
         "| Measurement | Typical real clip | 95% of real clips | Real clips outside | Fakes outside | "
         "AUC (95% interval) | Verdict |", "|---|---|---|---|---|---|---|"]
    for c in r["checks"]:
        unit = f" {c['unit']}" if c["unit"] else ""
        L.append(f"| {c['name']} | {c['typical_real']:.2f}{unit} | {_limit(c['unusual'], c['limit'], c['unit'])} | "
                 f"{c['real_outside']:.1%} of {c['n_real']} | {c['fake_outside']:.1%} of {c['n_fake']} | "
                 f"{c['auc']:.3f} ({c['auc_low']:.3f} to {c['auc_high']:.3f}) | **{c['verdict']}** |")
    if r["skipped"]:
        L += ["", "Skipped, too few clips: " + ", ".join(r["skipped"]) + "."]
    if r["unreadable"]:
        L += ["", f"{len(r['unreadable'])} clips had no readable sound, e.g. {r['unreadable'][0]}"]
    if r["second_dataset"]:
        L += ["", "Normal in a second dataset (real DeepSpeak train-identity clips). If it differs, "
                  "'normal' must be measured again for each kind of footage:", "",
              "| Measurement | LAV-DF, 95% of real clips | DeepSpeak, 95% of real clips |", "|---|---|---|"]
        for c in r["checks"]:
            if d := r["second_dataset"].get(c["key"]):
                L.append(f"| {c['name']} | {_limit(c['unusual'], c['limit'], c['unit'])} | "
                         f"{_limit(c['unusual'], d['limit'], c['unit'])} ({d['n']} clips) |")
    L += ["",
          "- **KEEP:** better than guessing, and fakes fall outside at least twice as often as real clips.",
          "- **WEAK:** better than guessing, but fakes do not fall outside twice as often. Not evidence by itself.",
          "- **DROP:** no better than guessing here. Leave it off the explanation page.", "",
          "Pitch movement is the distance in semitones between the low (10%) and high (90%) end of the pitch. "
          "'Changed part only' compares the faked words with random pieces of real clips of the same lengths. The "
          "position of the faked words comes from LAV-DF's labels; on a new video the system must find it itself.",
          "", "These are dev results on one dataset. Check KEEP rows on other data before claiming they work in "
              "general.", ""]
    return "\n".join(L)


def _plot(rows: list[dict], checks: list[dict], path: Path) -> None:
    try:
        import matplotlib
    except ImportError:  # matplotlib is optional outside Colab
        return
    if not checks:
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(checks), figsize=(4 * len(checks), 3.4), squeeze=False)
    fakes = {c.key: c.fakes for c in CHECKS}
    for ax, c in zip(axes[0], checks):
        real, fake = _column(rows, c["key"], "dev", ("real",)), _column(rows, c["key"], "dev", fakes[c["key"]])
        lo, hi = np.percentile(np.r_[real, fake], [0.5, 99.5])
        # the gap only takes multiples of one frame, so give each value its own bar
        bins = np.arange(-FRAME_S / 2, 16 * FRAME_S, FRAME_S) if c["key"] == "lip_gap_s" else np.linspace(lo, hi, 25)
        ax.hist(real, bins, density=True, alpha=0.55, color="#2563eb", label="Real")
        ax.hist(fake, bins, density=True, alpha=0.55, color="#dc2626", label="Fake")
        ax.axvline(c["limit"], color="black", ls="--", lw=1.2, label="Limit from real clips")
        ax.set_title(f"{c['name']}\n{c['verdict']}", fontsize=10)
        ax.set_xlabel(c["unit"] or "SyncNet confidence")
        ax.set_yticks([])
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Normal ranges from real clips, and whether fakes fall outside them.")
    p.add_argument("--scores", required=True, help="LAV-DF score folder with train.jsonl and dev.jsonl (6b)")
    p.add_argument("--root", required=True, help="the unpacked LAV-DF subset (5b / 6a)")
    p.add_argument("--ds-calib", help="optional: DeepSpeak calibration scores with calib.jsonl (7f)")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    print(to_markdown(run(args.scores, args.root, args.out, args.ds_calib)))


if __name__ == "__main__":
    main()
