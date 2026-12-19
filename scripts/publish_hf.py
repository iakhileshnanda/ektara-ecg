"""Build the Hugging Face model page and online demo, and upload them if asked.

Usage: python scripts/publish_hf.py             build only, into release/hf/
       python scripts/publish_hf.py --upload    also publish the model page (needs `hf auth login`)
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi

OUT = Path("release/hf")
JUNK = shutil.ignore_patterns("__pycache__")
SPACE_CARD = """---
title: LeadLite ECG demo
emoji: 🫀
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: mit
---

One small ECG model that keeps working when most leads are missing. Switch leads off and watch the
scores change. **Research only. Not a medical device, and not for diagnosis.**

Code: MIT. Weights and example ECGs: CC BY 4.0, from PTB-XL 1.0.3 (Wagner et al., PhysioNet,
[DOI 10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45)).
"""
REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.16.0+cpu
matplotlib
numpy
onnxruntime
pandas
pyyaml
safetensors
scikit-learn
scipy
wfdb
"""


def build() -> tuple[Path, Path]:
    if OUT.exists():
        shutil.rmtree(OUT)
    model, space = OUT / "model", OUT / "space"
    for name in ("leadlite-5", "leadlite-71"):
        shutil.copytree(Path("release") / name, model / name)
    shutil.copyfile("model_card.md", model / "README.md")
    (model / "reports").mkdir()
    shutil.copyfile("reports/reliability.png", model / "reports/reliability.png")

    shutil.copytree("src/leadlite", space / "leadlite", ignore=JUNK)
    shutil.copytree("release/leadlite-5", space / "model")
    for name in ("app.py", "examples.npz"):
        shutil.copyfile(Path("demo") / name, space / name)
    (space / "README.md").write_text(SPACE_CARD, encoding="utf-8")
    (space / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    return model, space


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--demo", action="store_true", help="also upload the demo (paid account)")
    args = parser.parse_args()
    model, space = build()
    print(f"built {model} and {space}")
    if not args.upload:
        return
    api = HfApi()
    user = api.whoami()["name"]
    api.create_repo(f"{user}/leadlite", exist_ok=True)
    api.upload_folder(repo_id=f"{user}/leadlite", folder_path=model)
    print(f"https://huggingface.co/{user}/leadlite")
    if not args.demo:
        return
    api.create_repo(f"{user}/leadlite-demo", repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(repo_id=f"{user}/leadlite-demo", repo_type="space", folder_path=space)
    print(f"https://huggingface.co/spaces/{user}/leadlite-demo")


if __name__ == "__main__":
    main()
