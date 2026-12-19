"""Train one model from a YAML config. Tunes on fold 9 only and never loads fold 10.

Usage: python -m leadlite.train --config configs/baseline_12lead.yaml [--max-epochs 1]
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from leadlite.data.augment import augment
from leadlite.data.leads import LEAD_SETS, lead_mask, random_masks
from leadlite.data.ptbxl import TRAIN_FOLDS, VAL_FOLD, load_norm_stats, load_split
from leadlite.metrics import macro_auc
from leadlite.models import build_model


def git_commit() -> str:
    def git(*args: str) -> str:
        result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
        return result.stdout.strip()

    try:
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def snapshot_code(run_dir: Path) -> str:
    """Copy the package into the run and return its fingerprint, so a result is traceable."""
    package = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        rel = path.relative_to(package)
        digest.update(rel.as_posix().encode() + path.read_bytes())
        target = run_dir / "code" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    return digest.hexdigest()


def random_crops(x: torch.Tensor, length: int) -> torch.Tensor:
    """A different random window for each record in the batch."""
    starts = torch.randint(0, x.shape[-1] - length + 1, (x.shape[0], 1, 1), device=x.device)
    index = starts + torch.arange(length, device=x.device)
    return x.gather(2, index.expand(-1, x.shape[1], -1))


def forward(model: nn.Module, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Hide leads, and tell the model which ones are hidden if it has an input for that."""
    if mask is None:
        return model(x)
    x = x * mask[:, :, None]
    return model(x, mask) if getattr(model, "mask_input", False) else model(x)


@torch.no_grad()
def predict(
    model: nn.Module,
    x: torch.Tensor,
    crop: int,
    stride: int,
    pool: str,
    batch_size: int,
    mask: torch.Tensor | None = None,
    precise: bool = False,
) -> np.ndarray:
    """Probabilities pooled over overlapping windows covering the whole record.

    mask: one lead mask, shape (12,), used for every record.
    precise: skip the fast, rounded arithmetic. All reported scores use the fast path.
    """
    model.eval()
    out = []
    for batch in x.split(batch_size):
        windows = batch.unfold(2, crop, stride).transpose(1, 2)  # (n, windows, leads, crop)
        n, w = windows.shape[:2]
        masks = None if mask is None else mask.expand(n * w, -1)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=not precise):
            logits = forward(model, windows.flatten(0, 1), masks)
        probs = logits.float().sigmoid().view(n, w, -1)
        out.append(probs.amax(1) if pool == "max" else probs.mean(1))
    return torch.cat(out).cpu().numpy()


def train(cfg: dict, run_dir: Path) -> dict:
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processed, raw = Path(cfg["processed"]), Path(cfg["raw"])
    train_split, classes = load_split(processed, raw, TRAIN_FOLDS, cfg["label_set"])
    val_split, _ = load_split(processed, raw, (VAL_FOLD,), cfg["label_set"])
    mean, std = load_norm_stats(processed)

    def to_device(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy((x - mean[:, None]) / std[:, None]).to(device)

    # All of PTB-XL at 100 Hz is about 1 GB, so it lives on the GPU: no data loader needed.
    x_train, y_train = to_device(train_split.x), torch.from_numpy(train_split.y).to(device)
    x_val = to_device(val_split.x)

    model = build_model(cfg, len(classes)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    batch_size, crop = cfg["batch_size"], cfg["crop"]
    steps = len(x_train) // batch_size
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=cfg["lr"], total_steps=steps * cfg["epochs"]
    )
    loss_fn = nn.BCEWithLogitsLoss()
    # A specialist always sees one lead set. A lead-robust model sees random ones, and is
    # judged on the mean score over all the named sets.
    leads, p_hide = cfg.get("leads", 12), cfg.get("lead_dropout", 0.0)
    if p_hide and leads != 12:
        raise ValueError("lead_dropout needs leads: 12")
    fixed_mask = None if leads == 12 else lead_mask(LEAD_SETS[leads], device)
    val_sets = list(LEAD_SETS) if p_hide else [leads]
    noise = {k: cfg.get(f"aug_{k}", 0.0) for k in ("scale", "wander", "noise")}
    print(f"{device}, {n_params:,} parameters, train {len(x_train)}, val {len(x_val)}", flush=True)

    history, best = [], -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.perf_counter()
        model.train()
        running = torch.zeros((), device=device)
        order = torch.randperm(len(x_train), device=device)
        for step in range(steps):
            idx = order[step * batch_size : (step + 1) * batch_size]
            xb = augment(random_crops(x_train[idx], crop), **noise)
            if p_hide:
                masks = random_masks(len(xb), p_hide, cfg["lead_mode"], device)
            else:
                masks = None if fixed_mask is None else fixed_mask.expand(len(xb), -1)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = loss_fn(forward(model, xb, masks), y_train[idx])
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            scheduler.step()
            running += loss.detach()
        train_loss = running.item() / steps  # .item() also waits for the GPU to finish
        train_seconds = time.perf_counter() - start

        by_set = {}
        for k in val_sets:
            mask = None if k == 12 else lead_mask(LEAD_SETS[k], device)
            probs = predict(
                model, x_val, crop, cfg["eval_stride"], cfg["eval_pool"], batch_size, mask
            )
            by_set[k] = macro_auc(val_split.y, probs)
        auc = float(np.mean([score for score, _ in by_set.values()]))
        per_class = np.mean([classwise for _, classwise in by_set.values()], axis=0)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_macro_auc": round(auc, 5),
            "val_auc_by_leads": {k: round(score, 5) for k, (score, _) in by_set.items()},
            "train_seconds": round(train_seconds, 2),
            "epoch_seconds": round(time.perf_counter() - start, 2),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if auc > best:
            best = auc
            torch.save(model.state_dict(), run_dir / "best.pt")
            best_per_class = dict(zip(classes, per_class.round(5).tolist(), strict=True))
        if epoch - max(history, key=lambda r: r["val_macro_auc"])["epoch"] >= cfg["patience"]:
            print("early stop")
            break
        if cfg.get("max_epochs") and epoch >= cfg["max_epochs"]:
            break

    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    return {
        "best_val_macro_auc": best,
        "best_val_auc_per_class": best_per_class,
        "parameters": n_params,
        "peak_gpu_gb": round(peak, 2),
        "n_train": len(x_train),
        "n_val": len(x_val),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--label-set")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config")
    parser.add_argument("--tag", default="", help="added to the run folder name")
    parser.add_argument("--max-epochs", type=int, help="stop early, keeping the full LR schedule")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    for key in ("seed", "label_set", "max_epochs"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)

    for item in args.set:
        key, value = item.split("=", 1)
        if key not in cfg:
            raise SystemExit(f"unknown config key: {key}")
        cfg[key] = yaml.safe_load(value)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = (
        Path("runs") / f"{stamp}_{args.config.stem}_{cfg['label_set']}_s{cfg['seed']}{args.tag}"
    )
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    commit, code = git_commit(), snapshot_code(run_dir)
    result = train(cfg, run_dir)
    result = {"commit": commit, "code_sha256": code, "torch": torch.__version__, **result}
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
