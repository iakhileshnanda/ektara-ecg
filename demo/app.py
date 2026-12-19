"""LeadLite demo: switch ECG leads off and watch the scores change. Research only.

It runs on the CPU with six bundled PTB-XL recordings. There is no upload, on purpose.

Usage: python demo/app.py
"""

from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
import torch
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from leadlite.data.leads import LEAD_SETS
from leadlite.data.ptbxl import LEADS
from leadlite.explain import integrated_gradients
from leadlite.release import cutoffs_for, load_release

HERE = Path(__file__).parent
RELEASE = next(p for p in (HERE / "model", HERE.parent / "release/leadlite-5") if p.exists())
FULL, CFG = load_release(RELEASE)
SESSION = ort.InferenceSession(str(RELEASE / "model.onnx"), providers=["CPUExecutionProvider"])
EXAMPLES = np.load(HERE / "examples.npz")

NAMES = {
    "NORM": "Normal",
    "MI": "Heart attack signs",
    "STTC": "ST/T change",
    "CD": "Conduction problem",
    "HYP": "Enlarged muscle",
}
SHOWN = [n.replace("AV", "aV") for n in LEADS]
PRESETS = {
    "All 12": 12,
    "6 limb leads": 6,
    "I, II, III, V2": 4,
    "I, II, V2": 3,
    "I, II": 2,
    "Lead I (watch)": 1,
}
UP, DOWN, INK = "#b3470b", "#2f6fbf", "#1b2430"


def true_labels(i: int) -> str:
    return ", ".join(NAMES[c] for c, v in zip(CFG["classes"], EXAMPLES["y"][i], strict=True) if v)


CHOICES = [
    (f"ECG {EXAMPLES['ecg_id'][i]}: {true_labels(i)}", i) for i in range(len(EXAMPLES["ecg_id"]))
]


def scores(i: int, present: list[str]) -> np.ndarray:
    flags = np.array([[float(n in present) for n in SHOWN]], dtype=np.float32)
    feed = {"ecg_mv": EXAMPLES["x"][i : i + 1], "lead_present": flags}
    return SESSION.run(None, feed)[0][0]


def saliency(i: int, present: list[str], label: int) -> np.ndarray:
    flags = torch.tensor([float(n in present) for n in SHOWN])
    x = FULL.normalise(torch.from_numpy(EXAMPLES["x"][i : i + 1]), flags[None])[0]
    push, _ = integrated_gradients(
        FULL.model, x, label, CFG["crop"], CFG["stride"], steps=32, mask=flags
    )
    return push.numpy()


def score_table(i: int, present: list[str], p: np.ndarray) -> str:
    cuts, tuned = cutoffs_for(CFG, {n.upper() for n in present})
    rows = []
    for c, value, cut, true in zip(CFG["classes"], p, cuts, EXAMPLES["y"][i], strict=True):
        says, real = value >= cut, true > 0
        rows.append(
            f"<tr><th scope='row'>{NAMES[c]}</th>"
            f"<td class='bar'><i style='width:{value:.1%}'></i><b style='left:{cut:.1%}'></b></td>"
            f"<td class='num'>{value:.0%}</td><td>{'Yes' if says else 'No'}</td>"
            f"<td>{'Yes' if real else 'No'}</td><td>{'✓' if says == real else '✗ wrong'}</td></tr>"
        )
    note = (
        "The line on each bar is the yes/no cut-off."
        if tuned
        else "The line on each bar is the yes/no cut-off. It was not tuned for this set of leads, "
        "so treat the yes/no answers as rough."
    )
    return (
        "<div class='ll-wrap'><table class='ll'><thead><tr><th>Finding</th><th>Score</th><th></th>"
        "<th>Model says</th><th>Label says</th><th></th></tr></thead><tbody>"
        + "".join(rows)
        + f"</tbody></table></div><p class='ll-note'>{note}</p>"
    )


def draw(i: int, present: list[str], push: np.ndarray) -> Figure:
    """Only the leads that are switched on: one column for up to four, otherwise two."""
    x = EXAMPLES["x"][i]
    t = np.arange(x.shape[1]) / CFG["sampling_rate"]
    limit = np.quantile(np.abs(push[push != 0]), 0.995) if (push != 0).any() else 1.0
    on = [k for k, name in enumerate(SHOWN) if name in present]
    columns = 1 if len(on) <= 4 else 2
    rows = -(-len(on) // columns)
    fig = Figure(figsize=(11, 1.5 * rows + 0.6), layout="constrained")
    axes = fig.subplots(rows, columns, sharex=True, squeeze=False).T.ravel()
    for ax in axes[len(on) :]:
        ax.axis("off")
    for k, ax in zip(on, axes, strict=False):
        size = np.clip(push[k] / limit, -1, 1)[:-1]
        points = np.stack([t, x[k]], axis=1)
        colours = [to_rgba(UP if s > 0 else DOWN, 0.75 * abs(s)) for s in size]
        ax.add_collection(
            LineCollection(np.stack([points[:-1], points[1:]], 1), colors=colours, lw=6)
        )
        ax.plot(t, x[k], color=INK, lw=0.8)
        ax.set_ylabel(SHOWN[k], rotation=0, ha="right", va="center", color=INK, fontsize=12)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", color="#e4e7eb", lw=0.6)
        ax.tick_params(labelbottom=True, labelsize=8)
    axes[0].set_xlim(0, 10)
    fig.supxlabel("seconds", fontsize=10)
    return fig


def run(i: int, present: list[str], label: str) -> tuple[str, Figure | None]:
    if not present:
        return "<p class='ll-note'><b>Switch on at least one lead.</b></p>", None
    p = scores(i, present)
    return score_table(i, present, p), draw(
        i, present, saliency(i, present, list(NAMES).index(label))
    )


CSS = """
.ll-wrap{overflow-x:auto}
table.ll{width:100%;border-collapse:collapse;font-size:15px}
table.ll th,table.ll td{text-align:left;padding:8px 10px;
  border-bottom:1px solid var(--border-color-primary)}
table.ll td.num{text-align:right;font-variant-numeric:tabular-nums}
table.ll td.bar{position:relative;min-width:150px;width:40%}
table.ll td.bar i{display:block;height:14px;background:#b3470b;border-radius:0 3px 3px 0}
table.ll td.bar{padding-left:0;padding-right:0}
table.ll td.bar b{position:absolute;top:5px;bottom:5px;width:2px;background:var(--body-text-color)}
.ll-note{margin-top:8px}
@media(max-width:640px){
  table.ll{font-size:13px}
  table.ll th,table.ll td{padding:6px 5px}
  table.ll td.bar{min-width:70px;width:25%}
}
"""

with gr.Blocks(title="LeadLite demo", analytics_enabled=False) as demo:
    gr.Markdown(
        "# LeadLite: one heart model for any number of leads\n"
        "**Research only. Not a medical device, and not for diagnosis.** "
        "Pick a recording, switch leads off, and see what the model still finds."
    )
    with gr.Row():
        example = gr.Dropdown(CHOICES, value=0, label="Recording (PTB-XL test set)")
        explain = gr.Dropdown(
            [(v, k) for k, v in NAMES.items()], value="NORM", label="Colour the ECG for"
        )
    preset = gr.Radio(list(PRESETS), value="All 12", label="Quick lead sets")
    leads = gr.CheckboxGroup(SHOWN, value=SHOWN, label="Leads switched on")
    table = gr.HTML()
    gr.Markdown("### What moved the score")
    plot = gr.Plot(show_label=False)
    gr.Markdown(
        "Orange pushed the chosen score up, blue pushed it down. The colours show what the model "
        "used, not whether it was medically right.\n\n"
        "Leads III, aVR, aVL and aVF can be calculated from I and II. While those two are on, "
        "switching the other four off removes no information.\n\n"
        "ECGs: PTB-XL 1.0.3 (Wagner et al., PhysioNet, DOI 10.13026/kfzx-aw45), CC BY 4.0. "
        "The examples were chosen by a fixed rule, not by how well the model does."
    )

    preset.input(
        lambda name: [
            n for n, k in zip(SHOWN, LEADS, strict=True) if k in LEAD_SETS[PRESETS[name]]
        ],
        preset,
        leads,
    )

    @leads.input(inputs=leads, outputs=preset)
    def match_preset(present: list[str]) -> str | None:
        now = {n.upper() for n in present}
        return next((k for k, v in PRESETS.items() if set(LEAD_SETS[v]) == now), None)

    gr.on(
        [demo.load, example.change, leads.change, explain.change],
        run,
        [example, leads, explain],
        [table, plot],
        show_progress="minimal",
    )

if __name__ == "__main__":
    demo.launch(css=CSS)
