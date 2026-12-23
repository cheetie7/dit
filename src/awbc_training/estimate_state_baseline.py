"""Estimate the local mean and population standard deviation of progress increments."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from awbc_data import DatasetSource
from awbc_data.iql_dense import load_progress, progress_windows
from .config import apply_overrides
from .match_state_features import distribution


def compute_progress_table(dataset_root, train_episode_ids, progress_path, action_horizon):
    """Compute signed progress differences for every eligible training window."""
    if action_horizon <= 0:
        raise ValueError("action_horizon must be positive")
    source = DatasetSource(dataset_root)
    train_ids = sorted(train_episode_ids)
    potentials, fingerprint = load_progress(progress_path, source, episode_ids=train_ids, allow_partial=True)
    columns = {key: [] for key in ("sample_indices", "episode_ids", "frame_indices", "end_frame_indices",
                                   "valid_lengths", "progress_deltas", "progress_start", "progress_end")}
    for eid in train_ids:
        rows = source.rows[eid]
        starts, lengths, deltas = progress_windows(potentials[eid], action_horizon)
        columns["sample_indices"].append(rows["index"][starts])
        columns["episode_ids"].append(rows["episode_index"][starts])
        columns["frame_indices"].append(starts)
        columns["end_frame_indices"].append(starts + lengths)
        columns["valid_lengths"].append(lengths)
        columns["progress_deltas"].append(deltas)
        columns["progress_start"].append(potentials[eid][starts])
        columns["progress_end"].append(potentials[eid][starts + lengths])
    table = {key: torch.from_numpy(np.concatenate(pieces)) for key, pieces in columns.items()}
    return table, fingerprint


@torch.inference_mode()
def estimate_baseline(table, neighbors, top_k=50):
    """Join global sample IDs and average only the first K ordered neighbors."""
    query_ids = neighbors["query_indices"].long()
    neighbor_ids = neighbors["neighbor_indices"]
    if (top_k <= 0 or neighbor_ids.ndim != 2 or neighbor_ids.shape[0] != len(query_ids)
            or neighbor_ids.shape[1] < top_k):
        raise ValueError(f"Stage 2 must contain at least {top_k} neighbors for every query")
    neighbor_ids = neighbor_ids[:, :top_k].long().contiguous()
    sample_ids, order = table["sample_indices"].long().sort()
    if (not len(sample_ids) or sample_ids.unique_consecutive().numel() != len(sample_ids)
            or not torch.equal(query_ids.sort().values, sample_ids)):
        raise ValueError("Stage 2 queries differ from the eligible training windows; rerun Stage 2 with this horizon")
    queries = order[torch.searchsorted(sample_ids, query_ids)]
    positions = torch.searchsorted(sample_ids, neighbor_ids)
    if (positions >= len(sample_ids)).any() or not torch.equal(sample_ids[positions], neighbor_ids):
        raise ValueError("Stage 2 contains neighbors without valid progress endpoints at this horizon")
    matched = order[positions]
    episodes = table["episode_ids"][matched]
    if (not torch.equal(episodes, neighbors["neighbor_episode_ids"][:, :top_k])
            or not torch.equal(table["frame_indices"][matched], neighbors["neighbor_frame_indices"][:, :top_k])):
        raise ValueError("Stage 2 neighbor episode/frame indices disagree with the dataset")
    sorted_episodes = episodes.sort(dim=1).values
    if ((episodes == table["episode_ids"][queries, None]).any()
            or (sorted_episodes[:, 1:] == sorted_episodes[:, :-1]).any()):
        raise ValueError("Matched neighbors must come from distinct other trajectories")

    deltas = table["progress_deltas"].double()
    matched_deltas = deltas[matched]
    local_std, baseline = torch.std_mean(matched_deltas, dim=1, correction=0)
    result = {"query_indices": query_ids,
              **{key: table[key][queries] for key in ("episode_ids", "frame_indices", "end_frame_indices",
                                                      "valid_lengths", "progress_deltas")},
              "baseline": baseline, "local_std": local_std}
    return result


def run(config):
    start = perf_counter()
    path, output = Path(config["state_neighbors_path"]), Path(config["output_dir"])
    if output.exists():
        raise FileExistsError(f"Baseline cache directory already exists: {output}")
    matching_report = json.loads((path.parent / "retrieval_report.json").read_text())
    neighbors = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    dataset_root = config.get("dataset_root") or matching_report["dataset_root"]
    progress_path = config.get("progress_path") or matching_report["progress_path"]
    horizon, top_k = config["action_horizon"], config["top_k"]
    table, fingerprint = compute_progress_table(dataset_root, matching_report["train_episode_ids"], progress_path, horizon)
    result = estimate_baseline(table, neighbors, top_k)
    del neighbors, table
    deltas = result["progress_deltas"]
    report = {
        "state_neighbors_path": str(path.resolve()),
        "dataset_root": str(Path(dataset_root).resolve()),
        "progress_path": str(Path(progress_path).resolve()),
        "progress_sha256": fingerprint,
        "matching_progress_sha256": matching_report["progress_sha256"],
        "train_episode_ids": matching_report["train_episode_ids"],
        "matching_action_horizon": matching_report["action_horizon"],
        "action_horizon": horizon,
        "top_k": top_k,
        "query_count": len(deltas),
        "short_tail_windows": int((result["valid_lengths"] < horizon).sum()),
        "window_end": "min(start + action_horizon, terminal_frame)",
        "progress_interpolation": "linear, progress_raw",
        "neighbor_weighting": "uniform",
        "standard_deviation_correction": 0,
        "positive_progress_deltas": int((deltas > 0).sum()),
        "negative_progress_deltas": int((deltas < 0).sum()),
        "zero_progress_deltas": int((deltas == 0).sum()),
        "progress_delta_distribution": distribution(deltas),
        "baseline_distribution": distribution(result["baseline"]),
        "local_std_distribution": distribution(result["local_std"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "cache"
        staging.mkdir()
        torch.save(result, staging / "state_baselines.pt")
        report["elapsed_seconds"] = perf_counter() - start
        (staging / "baseline_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staging.rename(output)
    print(f"Saved {report['query_count']} state baselines (horizon={horizon}, K={top_k}) to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/state_baseline.json"))
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    run(apply_overrides(json.loads(args.config.read_text()), args.overrides))


if __name__ == "__main__":
    main()
