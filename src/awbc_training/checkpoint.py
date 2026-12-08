import math
import os
from pathlib import Path

import torch


def atomic_save(state, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_best_validation(directory, metric):
    path = directory / "best_checkpoint.pt"
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        best = state.get("best_validation")
        if best is not None and best["metric"] == metric:
            return best
    return None


def save_best_validation(directory, best, *, metric, loss, state_dict, weights=None):
    if not math.isfinite(loss):
        raise FloatingPointError(f"Validation produced nonfinite {metric}")
    if best is not None and loss >= best["loss"]:
        return best
    state = state_dict()
    best = {"metric": metric, "loss": loss, "global_step": state["global_step"]}
    if weights is not None:
        best["weights"] = weights
    directory.mkdir(parents=True, exist_ok=True)
    atomic_save({**state, "best_validation": best}, directory / "best_checkpoint.pt")
    return best


def save_checkpoint(state, directory, epoch_number=None, keep_last_n=3, *, step_number=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_save(state, directory / "latest_checkpoint.pt")
    if step_number is not None or epoch_number is not None:
        prefix = "step" if step_number is not None else "epoch"
        name = f"step_{step_number:08d}.pt" if step_number is not None else f"epoch_{epoch_number:04d}.pt"
        atomic_save(state, directory / name)
        periodic = sorted(directory.glob(f"{prefix}_*.pt"))
        for old in periodic[:-keep_last_n] if keep_last_n else periodic:
            old.unlink()
