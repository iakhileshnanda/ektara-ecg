"""Draw the charts in reports/ and fill the number tables in README.md and model_card.md.

Tables sit between <!-- begin:NAME --> and <!-- end:NAME --> and are never typed by hand.

Usage: python scripts/make_reports.py [--final runs/final_test.json]
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from leadlite.data.external import MAIN_LABELS
from leadlite.data.leads import LEAD_SETS

SIZES = list(LEAD_SETS)
PUBLISHED = {"superclass": 0.930, "all": 0.919}  # resnet1d_wang, Strodthoff et al.
NAMES = {
    "NORM": "Normal",
    "MI": "Heart attack signs (MI)",
    "STTC": "ST/T change",
    "CD": "Conduction problem",
    "HYP": "Enlarged muscle (hypertrophy)",
}
EXTERNAL = {
    "SR": "Normal sinus rhythm",
    "AFIB": "Atrial fibrillation",
    "SBRAD": "Sinus bradycardia",
    "STACH": "Sinus tachycardia",
    "1AVB": "First-degree AV block",
    "CLBBB": "Left bundle branch block",
    "CRBBB": "Right bundle branch block",
}
SOURCES = {"ptbxl_fold9": "PTB-XL fold 9", "georgia": "Georgia", "chapman_shaoxing": "Chapman"}
ACCENT, INK, GREY = "#b3470b", "#1b2430", "#6b7480"


def newest(pattern: str) -> dict:
    return json.loads(sorted(Path("runs").glob(pattern))[-1].read_text())


def table(head: list[str], rows: list[list[str]], right: str = "---:") -> str:
    rule = ["---"] + [right] * (len(head) - 1)
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, rule, *rows])


def with_ci(row: dict) -> str:
    return f"{row['auc']:.3f} ({row['ci95'][0]:.3f} to {row['ci95'][1]:.3f})"


def tables(final: dict) -> dict[str, str]:
    five = {(r["group"], r["leads"]): r for r in final["superclass"]["rows"]}
    every = {(r["group"], r["leads"]): r for r in final["all"]["rows"]}
    outside = {(r["source"], r["group"], r["leads"]): r for r in newest("external_2*.json")["rows"]}
    speed = {r["run"]: r for r in newest("latency_*.json")["results"] if r["threads"] == 1}
    out = {}
    out["main"] = table(
        ["Leads", "One LeadLite (95% range)", "Separate LeadLites", "Separate baselines",
         "Never saw missing leads"],
        [[str(k), with_ci(five["robust", k]),
          *(f"{five[g, k]['auc']:.3f}" for g in ("lite", "base", "plain"))] for k in SIZES],
    )  # fmt: skip
    for name, rows in (("metrics", five), ("all71", every)):
        out[name] = table(
            ["Leads", "Macro AUC (95% range)", "Average precision", "F1", "Calibration error",
             "Brier score"],
            [[str(k), with_ci(r), *(f"{r[m]:.3f}" for m in ("ap", "f1", "ece", "brier"))]
             for k in SIZES for r in [rows["robust", k]]],
        )  # fmt: skip
    out["labels"] = table(
        ["Label", *(f"{k} lead{'s' if k > 1 else ''}" for k in SIZES)],
        [[n, *(f"{five['robust', k]['auc_per_class'][c]:.3f}" for k in SIZES)]
         for c, n in NAMES.items()],
    )  # fmt: skip
    out["external"] = table(
        ["Model", *SOURCES.values()],
        [[n, *(f"{outside[s, g, k]['main_auc']:.3f}" for s in SOURCES)]
         for g, k, n in [("robust", 12, "LeadLite, 12 leads"), ("robust", 2, "LeadLite, 2 leads"),
                         ("robust", 1, "LeadLite, 1 lead"), ("base", 12, "Baseline, 12 leads")]],
    )  # fmt: skip
    out["mapping"] = table(
        ["PTB-XL statement", "Meaning", "SNOMED CT codes"],
        [[c, EXTERNAL[c], ", ".join(codes)] for c, codes in MAIN_LABELS.items()],
        right="---",
    )
    size = []
    for group, label in (("robust", "LeadLite"), ("base", "Baseline")):
        run = next(r for r in final["superclass"]["runs"][group] if r in speed)
        info = json.loads((Path("runs") / run / "export.json").read_text())
        size.append([label, f"{info['parameters']:,}", f"{info['onnx_mb']:.1f} MB",
                     f"{speed[run]['median_ms']:.1f} ms"])  # fmt: skip
    out["size"] = table(["Model", "Parameters", "ONNX file", "CPU time per ECG"], size)
    return out


def clean(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e7eb", lw=0.8)
    ax.set_axisbelow(True)


def lead_curve(final: dict, out: Path) -> None:
    rows = {(r["group"], r["leads"]): r for r in final["superclass"]["rows"]}
    x = range(len(SIZES))
    auc = {g: [rows[g, k]["auc"] for k in SIZES] for g in ("robust", "lite", "plain")}
    low = [rows["robust", k]["ci95"][0] for k in SIZES]
    high = [rows["robust", k]["ci95"][1] for k in SIZES]
    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    ax.fill_between(x, low, high, color=ACCENT, alpha=0.15, lw=0)
    ax.plot(x, auc["plain"], color=GREY, lw=2, ls="--", marker="o", ms=5)
    ax.plot(x, auc["lite"], color=INK, lw=0, marker="o", ms=12, mfc="none", mew=1.8,
            label="Separate LeadLite for each lead set")  # fmt: skip
    ax.plot(x, auc["robust"], color=ACCENT, lw=2, marker="o", ms=6, label="One LeadLite")
    ax.plot(0, PUBLISHED["superclass"], color=INK, marker="_", ms=24, mew=2.5, lw=0,
            label="Published 12-lead score (0.930)")  # fmt: skip
    for i, v in enumerate(auc["robust"]):
        ax.annotate(f"{v:.3f}", (i, v), xytext=(0, 14), textcoords="offset points", ha="center")
    ax.annotate("same design, never trained\nwith missing leads", (3, auc["plain"][3]),
                xytext=(-12, -8), textcoords="offset points",
                ha="right", va="top", color=GREY)  # fmt: skip
    ax.set_xticks(x, ["12", "6\nlimb", "4\nI II III V2", "3\nI II V2", "2\nI II", "1\nI"])
    ax.set(ylim=(0.5, 1.0), xlabel="Leads available", ylabel="Macro AUC (0.5 is guessing)")
    ax.legend(loc="lower left", frameon=False)
    clean(ax)
    fig.savefig(out, dpi=160)


def reliability_plot(final: dict, out: Path) -> None:
    rows = {r["leads"]: r for r in final["superclass"]["rows"] if r["group"] == "robust"}
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.6), layout="constrained", sharey=True)
    for ax, k in zip(axes, (12, 3, 1), strict=True):
        bins = rows[k]["reliability"]
        ax.plot([0, 1], [0, 1], color=GREY, lw=1.5, ls="--")
        ax.plot([b["score"] for b in bins], [b["observed"] for b in bins],
                color=ACCENT, lw=2, marker="o", ms=6)  # fmt: skip
        ax.set(title=f"{k} lead{'s' if k > 1 else ''}", xlabel="Model's score",
               xlim=(0, 1), ylim=(0, 1), aspect="equal")  # fmt: skip
        clean(ax)
    axes[0].set_ylabel("Share that had the label")
    fig.savefig(out, dpi=160)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", type=Path, default=Path("runs/final_test.json"))
    parser.add_argument("--out", type=Path, default=Path("."), help="for a rehearsal")
    args = parser.parse_args()
    final = json.loads(args.final.read_text())
    (args.out / "reports").mkdir(parents=True, exist_ok=True)
    lead_curve(final, args.out / "reports/lead_curve.png")
    reliability_plot(final, args.out / "reports/reliability.png")
    made = tables(final)
    for name in ("README.md", "model_card.md"):
        text = Path(name).read_text(encoding="utf-8")
        for key in re.findall(r"<!-- begin:(\w+) -->", text):
            block = f"<!-- begin:{key} -->\n{made[key]}\n<!-- end:{key} -->"
            text = re.sub(
                rf"<!-- begin:{key} -->.*?<!-- end:{key} -->",
                lambda _, b=block: b,
                text,
                flags=re.S,
            )
        (args.out / name).write_text(text, encoding="utf-8", newline="\n")
    print("wrote the reports, README.md and model_card.md")


if __name__ == "__main__":
    main()
