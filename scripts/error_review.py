"""Review LeadLite's mistakes on fold 9 with all 12 leads, averaging its three trainings.

The 20 reviewed ECGs follow a fixed rule: for each of the five labels, the two highest-scoring
false alarms and the two lowest-scoring misses, with no patient used twice.

Usage: python scripts/error_review.py --robust RUNS
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.collections import LineCollection

from leadlite.calibrate import apply_temperature
from leadlite.data.leads import LEAD_SETS
from leadlite.data.ptbxl import LEADS, VAL_FOLD, load_metadata, load_statements
from leadlite.evaluate import load_fold, predict_signals
from leadlite.explain import integrated_gradients
from leadlite.metrics import class_aucs
from leadlite.models import build_model

QUALITY = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]


def rate(mask: np.ndarray, hit: np.ndarray) -> dict:
    return {"n": int(mask.sum()), "share": float(hit[mask].mean()) if mask.any() else None}


def draw(case: dict, signal: np.ndarray, saliency: np.ndarray, path: Path) -> None:
    t = np.arange(signal.shape[1]) / 100
    limit = np.quantile(np.abs(saliency), 0.995)
    fig, axes = plt.subplots(12, 1, figsize=(17, 15), sharex=True)
    for i, ax in enumerate(axes):
        points = np.stack([t, signal[i]], axis=1)
        lines = LineCollection(np.stack([points[:-1], points[1:]], 1), cmap="bwr", lw=5, alpha=0.6)
        lines.set_array(saliency[i, :-1])
        lines.set_clim(-limit, limit)
        ax.add_collection(lines)
        ax.plot(t, signal[i], color="black", lw=0.9)
        mid, half = np.median(signal[i]), max(0.5, np.abs(signal[i] - np.median(signal[i])).max())
        ax.set(xlim=(0, 10), ylim=(mid - half * 1.1, mid + half * 1.1))
        ax.set_ylabel(LEADS[i], rotation=0, labelpad=18)
        ax.grid(alpha=0.5)
    fig.suptitle(f"{case['ecg_id']}  {case['kind']} {case['label']}  score {case['score']:.2f}  "
                 f"codes {case['codes']}")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robust", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    cfg = yaml.safe_load((args.robust[0] / "config.yaml").read_text())
    x, split, classes, patients = load_fold(
        cfg["raw"], cfg["processed"], cfg["label_set"], VAL_FOLD
    )
    y = split.y > 0
    meta = load_metadata(Path(cfg["raw"])).loc[split.ecg_id]
    statements = load_statements(Path(cfg["raw"]))
    parent = statements.loc[statements["diagnostic"] == 1, "diagnostic_class"].to_dict()

    probs, cuts = [], []
    for run in args.robust:
        c = json.loads((run / "calibration.json").read_text())
        p = predict_signals(run, x, len(classes), LEAD_SETS[12])
        probs.append(apply_temperature(p, c["temperature"]["12"]))
        cuts.append(c["thresholds"]["12"])
    p, cut = np.mean(probs, axis=0), np.mean(np.array(cuts, dtype=float), axis=0)
    called = p >= cut

    # How sure the annotator was, per label: 100 is certain, 0 means not stated.
    sure = np.full(y.shape, np.nan)
    for row, codes in enumerate(meta["scp_codes"]):
        for code, value in codes.items():
            if code in parent:
                j = classes.index(parent[code])
                sure[row, j] = np.nanmax([sure[row, j], value])
    age = meta["age"].to_numpy()
    flagged = meta[QUALITY].notna().any(axis=1).to_numpy()
    n_labels = y.sum(axis=1)

    summary = {}
    for j, name in enumerate(classes):
        pos, neg, hit = y[:, j], ~y[:, j], called[:, j]
        s = sure[:, j]
        sub = {}
        for code in [k for k, v in parent.items() if v == name]:
            has = np.array([code in codes for codes in meta["scp_codes"]])
            if has.sum() >= 10:
                sub[code] = rate(has, hit)
        summary[name] = {
            "threshold": float(cut[j]),
            "found": rate(pos, hit),
            "false_alarms": int((hit & neg).sum()),
            "misses": int((~hit & pos).sum()),
            "found_by_certainty": {
                "100": rate(pos & (s == 100), hit),
                "15 to 80": rate(pos & (s > 0) & (s < 100), hit),
                "0 (not stated)": rate(pos & (s == 0), hit),
            },
            "found_by_code": sub,
            "found_alone": rate(pos & (n_labels == 1), hit),
            "found_with_others": rate(pos & (n_labels > 1), hit),
            "false_alarm_true_labels": {
                other: int((hit & neg & y[:, k]).sum()) for k, other in enumerate(classes) if k != j
            },
        }
    groups = {
        "under 50": age < 50,
        "50 to 69": (age >= 50) & (age < 70),
        "70 and over": age >= 70,
        "noise noted": flagged,
        "no noise noted": ~flagged,
    }
    by_group = {}
    for name, rows in groups.items():
        auc = class_aucs(y[rows].astype(np.float32), p[rows])
        by_group[name] = {
            "n": int(rows.sum()),
            "macro_auc": float(np.nanmean(auc)),
            "any_mistake": float((called != y)[rows].any(axis=1).mean()),
        }
    overall = {
        "n": len(y),
        "all_five_right": float((called == y).all(axis=1).mean()),
        "mistakes": int((called != y).sum()),
    }

    used, cases = set(), []
    for j in range(len(classes)):
        for kind, wrong, order in (
            ("false alarm", called[:, j] & ~y[:, j], np.argsort(-p[:, j], kind="stable")),
            ("miss", ~called[:, j] & y[:, j], np.argsort(p[:, j], kind="stable")),
        ):
            picked = 0
            for i in order:
                if wrong[i] and patients[i] not in used and picked < 2:
                    used.add(patients[i])
                    picked += 1
                    cases.append((kind, j, int(i)))

    stamp = time.strftime("%Y%m%d-%H%M%S")
    folder = args.out / f"errors_{stamp}"
    folder.mkdir(parents=True)
    models = []
    for run in args.robust:
        model = build_model(cfg, len(classes)).to(x.device)
        model.load_state_dict(torch.load(run / "best.pt", weights_only=True))
        models.append(model)
    out = []
    for number, (kind, j, i) in enumerate(cases, 1):
        parts = [integrated_gradients(m, x[i], j, cfg["crop"], cfg["eval_stride"]) for m in models]
        saliency = torch.stack([a for a, _ in parts]).mean(0).cpu().numpy()
        change = float(np.mean([c for _, c in parts]))
        share = np.abs(saliency).sum(axis=1) / np.abs(saliency).sum()
        row = meta.iloc[i]
        case = {
            "number": number,
            "ecg_id": int(split.ecg_id[i]),
            "kind": kind,
            "label": classes[j],
            "score": float(p[i, j]),
            "scores_by_seed": [float(q[i, j]) for q in probs],
            "threshold": float(cut[j]),
            "scores": dict(zip(classes, p[i].round(3).tolist(), strict=True)),
            "true_labels": [c for k, c in enumerate(classes) if y[i, k]],
            "codes": row["scp_codes"],
            "report": row["report"],
            "age": None if np.isnan(row["age"]) else float(row["age"]),
            "noise_notes": {q: row[q] for q in QUALITY if isinstance(row[q], str)},
            "pacemaker": row["pacemaker"] if isinstance(row["pacemaker"], str) else None,
            "validated_by_human": bool(row["validated_by_human"]),
            "lead_share": dict(zip(LEADS, share.round(3).tolist(), strict=True)),
            "attribution_sum": float(saliency.sum()),
            "score_change": change,
        }
        out.append(case)
        np.savez_compressed(folder / f"{number:02d}.npz", signal=split.x[i], saliency=saliency)
        draw(case, split.x[i], saliency, folder / f"{number:02d}.png")
        top = sorted(case["lead_share"], key=case["lead_share"].get, reverse=True)[:3]
        print(number, case["ecg_id"], kind, classes[j], f"{case['score']:.3f}",
              np.round(case["scores_by_seed"], 2), "true", case["true_labels"], case["codes"],
              "| top", top, f"| adds up {case['attribution_sum']:.3f} of {change:.3f}",
              case["noise_notes"], case["pacemaker"] or "", "|", case["report"])  # fmt: skip
    result = {"runs": [r.name for r in args.robust], "overall": overall, "by_label": summary,
              "by_group": by_group, "cases": out}  # fmt: skip
    (folder / "review.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps({"overall": overall, "by_label": summary, "by_group": by_group}, indent=1))
    print(f"saved {folder}")


if __name__ == "__main__":
    main()
