"""Export raw and locally normalized state-conditioned advantages from Stage 3."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from awbc_data.advantage import window_metadata
from .config import apply_overrides
from .estimate_state_baseline import compute_progress_table, estimate_baseline
from .match_state_features import distribution


ADVANTAGE_FIELDS = {
    "advantage_raw": "progress_delta - local_value",
    "advantage_normalized": "(progress_delta - local_value) / max(local_std, sigma_min)",
}


def compute_advantages(progress_delta, local_value, local_std, sigma_min=0.005):
    if not math.isfinite(sigma_min) or sigma_min <= 0:
        raise ValueError("sigma_min must be finite and positive")
    if not torch.isfinite(local_std).all() or (local_std < 0).any():
        raise ValueError("Local population standard deviations must be finite and nonnegative")
    raw = progress_delta.double() - local_value.double()
    normalized = raw / local_std.double().clamp_min(sigma_min)
    if not torch.isfinite(raw).all() or not torch.isfinite(normalized).all():
        raise ValueError("State-conditioned advantages must be finite")
    return raw, normalized


@torch.inference_mode()
def export_records(baselines, table, neighbors, horizon, top_k, sigma_min):
    # Confirm these neighbors and progress labels are the ones behind the saved baseline.
    reference = estimate_baseline(table, neighbors, top_k)
    for key, expected in reference.items():
        actual = baselines[key]
        matches = (torch.allclose(actual.double(), expected.double(), atol=1e-12, rtol=1e-12)
                   if expected.is_floating_point() else torch.equal(actual, expected))
        if not matches:
            raise ValueError(f"Stage 3 {key} differs from the supplied progress table or Stage 2 cache")

    sample_ids, order = table["sample_indices"].sort()
    positions = order[torch.searchsorted(sample_ids, baselines["query_indices"])]
    scores = neighbors["similarities"][:, :top_k].double()
    if scores.shape != (len(positions), top_k) or not torch.isfinite(scores).all():
        raise ValueError("Stage 2 must provide finite similarity scores for the selected neighbors")
    raw, normalized = compute_advantages(baselines["progress_deltas"], baselines["baseline"],
                                         baselines["local_std"], sigma_min)
    columns = {
        "sample_index": baselines["query_indices"],
        "episode_index": baselines["episode_ids"],
        "frame_index": baselines["frame_indices"],
        "valid_length": baselines["valid_lengths"],
        "progress_start": table["progress_start"][positions],
        "progress_end": table["progress_end"][positions],
        "progress_delta": baselines["progress_deltas"],
        "local_value": baselines["baseline"],
        "local_std": baselines["local_std"],
        "advantage_raw": raw,
        "advantage_normalized": normalized,
        "mean_similarity": scores.mean(dim=1),
        "min_similarity": scores.amin(dim=1),
        "max_similarity": scores.amax(dim=1),
    }
    records = []
    for values in zip(*(column.tolist() for column in columns.values()), strict=True):
        row = dict(zip(columns, values))
        records.append({**window_metadata(row["episode_index"], row["frame_index"], row["valid_length"], horizon),
                        **row, "neighbor_count": top_k})
    floor_count = int((baselines["local_std"] < sigma_min).sum())
    report = {"record_count": len(records), "sigma_floor_count": floor_count,
              "sigma_floor_fraction": floor_count / len(records),
              "raw_advantage_distribution": distribution(raw),
              "normalized_advantage_distribution": distribution(normalized),
              "local_std_distribution": distribution(baselines["local_std"]),
              "positive_advantages": int((raw > 0).sum()), "negative_advantages": int((raw < 0).sum()),
              "zero_advantages": int((raw == 0).sum())}
    return records, report


def run(config):
    start = perf_counter()
    path, output = Path(config["state_baselines_path"]), Path(config["output_dir"])
    if output.exists():
        raise FileExistsError(f"Advantage export directory already exists: {output}")
    baseline_report = json.loads((path.parent / "baseline_report.json").read_text())
    neighbors_path = Path(config.get("state_neighbors_path") or baseline_report["state_neighbors_path"])
    dataset_root = Path(config.get("dataset_root") or baseline_report["dataset_root"])
    progress_path = config.get("progress_path") or baseline_report["progress_path"]
    horizon, top_k, sigma_min = baseline_report["action_horizon"], baseline_report["top_k"], config["sigma_min"]
    train_ids = baseline_report["train_episode_ids"]
    table, fingerprint = compute_progress_table(dataset_root, train_ids, progress_path, horizon)
    if fingerprint != baseline_report["progress_sha256"]:
        raise ValueError("Progress labels have changed since Stage 3; recompute the baseline first")
    baselines = torch.load(path, map_location="cpu", weights_only=True)
    neighbors = torch.load(neighbors_path, map_location="cpu", weights_only=True, mmap=True)
    records, report = export_records(baselines, table, neighbors, horizon, top_k, sigma_min)
    version = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = {"source": "state_matching", "semantics": "advantage", "window_length": horizon,
                "sampling_frequency": json.loads((dataset_root / "meta/info.json").read_text())["fps"],
                "training_trajectory_ids": train_ids, "evaluation_trajectory_ids": train_ids,
                "model_version": version, "advantage_definition": "state-conditioned progress differences",
                "advantage_fields": ADVANTAGE_FIELDS, "record_count": len(records), "train_stride": 1,
                "sigma_min": sigma_min, "neighbor_count": top_k, "window_end": baseline_report["window_end"],
                "state_baselines_path": str(path.resolve()), "state_neighbors_path": str(neighbors_path.resolve()),
                "dataset_root": str(dataset_root.resolve()), "progress_path": str(Path(progress_path).resolve()),
                "progress_sha256": fingerprint, "standard_deviation_correction": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "export"
        staging.mkdir()
        with (staging / "advantages.jsonl").open("w") as stream:
            for row in records:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        (staging / "advantages.metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        report.update(action_horizon=horizon, top_k=top_k, sigma_min=sigma_min, elapsed_seconds=perf_counter() - start)
        (staging / "advantage_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staging.rename(output)
    print(f"Exported {len(records)} windows with both advantage versions to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/state_advantage.json"))
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    run(apply_overrides(json.loads(args.config.read_text()), args.overrides))


if __name__ == "__main__":
    main()
