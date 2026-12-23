"""Exact cross-trajectory state matching over cached Stage 1 features."""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from tqdm.auto import tqdm

from awbc_data import DatasetSource
from awbc_data.iql_dense import load_progress, progress_windows
from .config import apply_overrides
from .runtime import resolve_device


@dataclass
class RetrievalConfig:
    visual_similarity: str = "cosine"
    visual_normalization: str = "map_to_01"
    proprio_similarity: str = "rbf"
    proprio_kernel_sigma: float = 1.0
    visual_weight: float = 0.5
    proprio_weight: float = 0.5
    camera_aggregation: str = "mean"
    exclude_same_episode: bool = True
    top_k_per_episode: int = 1
    top_k: int = 50
    similarity_threshold: float | None = None
    query_batch_size: int = 512
    device: str = "cuda"
    dtype: str = "float32"
    cache_all_neighbors: bool = True

    def __post_init__(self):
        fixed = {"visual_similarity": "cosine", "visual_normalization": "map_to_01",
                 "proprio_similarity": "rbf", "camera_aggregation": "mean",
                 "exclude_same_episode": True, "top_k_per_episode": 1,
                 "similarity_threshold": None, "dtype": "float32", "cache_all_neighbors": True}
        for name, value in fixed.items():
            if getattr(self, name) != value:
                raise ValueError(f"Stage 2 requires retrieval.{name}={value!r}")
        if not math.isfinite(self.proprio_kernel_sigma) or self.proprio_kernel_sigma <= 0:
            raise ValueError("proprio_kernel_sigma must be finite and positive")
        if min(self.visual_weight, self.proprio_weight) < 0 or not math.isclose(
                self.visual_weight + self.proprio_weight, 1.):
            raise ValueError("Visual and proprio weights must be nonnegative and sum to 1")
        if self.top_k <= 0 or self.query_batch_size <= 0:
            raise ValueError("top_k and query_batch_size must be positive")


def matching_features(cache, metadata, dataset_root, progress_path, action_horizon):
    """Select train windows with both progress endpoints using the original global frame IDs."""
    if action_horizon <= 0:
        raise ValueError("action_horizon must be positive")
    source = DatasetSource(dataset_root)
    train_ids = sorted(metadata["train_episode_ids"])
    if not train_ids or set(train_ids) & set(metadata["val_episode_ids"]):
        raise ValueError("Stage 1 must contain a nonempty training split disjoint from validation")
    potentials, progress_sha256 = load_progress(progress_path, source, episode_ids=train_ids, allow_partial=True)

    samples, episodes, frames = [], [], []
    for eid in train_ids:
        rows = source.rows[eid]
        starts, _, _ = progress_windows(potentials[eid], action_horizon)
        samples.append(rows["index"][starts])
        episodes.append(rows["episode_index"][starts])
        frames.append(rows["frame_index"][starts])

    samples, episodes, frames = (torch.from_numpy(np.concatenate(parts)).long()
                                  for parts in (samples, episodes, frames))
    global_ids, order = cache["sample_indices"].long().sort()
    if global_ids.unique_consecutive().numel() != len(global_ids):
        raise ValueError("Stage 1 sample indices must be unique")
    positions = torch.searchsorted(global_ids, samples)
    if (positions >= len(global_ids)).any() or not torch.equal(global_ids[positions], samples):
        raise ValueError("Stage 1 cache is missing eligible training sample indices")
    selected = order[positions]
    if (not torch.equal(cache["episode_ids"][selected], episodes)
            or not torch.equal(cache["frame_indices"][selected], frames)):
        raise ValueError("Stage 1 cache episode/frame indices disagree with the dataset")
    features = {key: cache[key][selected] for key in ("visual_features", "proprio_features")}
    features.update(sample_indices=samples, episode_ids=episodes, frame_indices=frames)
    valid_episode_ids = episodes.unique().tolist()
    return features, {"dataset_root": str(source.root), "progress_path": str(Path(progress_path).resolve()),
                      "progress_sha256": progress_sha256, "train_episode_ids": train_ids,
                      "eligible_episode_ids": valid_episode_ids,
                      "excluded_train_windows": sum(len(source.rows[eid]["index"]) - 1 for eid in train_ids) - len(samples),
                      "action_horizon": action_horizon, "train_stride": 1,
                      "window_end": "min(start + action_horizon, terminal_frame)",
                      "progress_interpolation": "linear, progress_raw"}


def state_similarities(query_visual, database_visual, query_proprio, database_proprio,
                       database_norms, num_cameras, config):
    """Flattened camera embeddings give the sum of corresponding camera dot products."""
    visual = (query_visual @ database_visual.T).div_(num_cameras).add_(1).mul_(0.5).clamp_(0, 1)
    query_norms = query_proprio.square().sum(dim=1, keepdim=True)
    distance = query_norms + database_norms
    distance.addmm_(query_proprio, database_proprio.T, alpha=-2)
    proprio = distance.clamp_min_(0).mul_(
        -1 / (2 * config.proprio_kernel_sigma ** 2 * query_proprio.shape[1])).exp_()
    fused = visual.mul(config.visual_weight).add_(proprio, alpha=config.proprio_weight)
    return visual, proprio, fused


@torch.inference_mode()
def match_states(features, config):
    """GPU query blocks, one grouped argmax per episode, then descending global ranking."""
    device = resolve_device(config.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = perf_counter()
    visual = features["visual_features"].to(device=device, dtype=torch.float32)
    proprio = features["proprio_features"].to(device=device, dtype=torch.float32)
    episode_ids = features["episode_ids"].to(device=device, dtype=torch.long)
    sample_ids = features["sample_indices"].to(device=device, dtype=torch.long)
    frame_ids = features["frame_indices"].to(device=device, dtype=torch.long)
    count, num_cameras, _ = visual.shape
    if not count or not num_cameras or not proprio.shape[1]:
        raise ValueError("State matching requires nonempty visual and proprio features")
    if not torch.isfinite(visual).all() or not torch.isfinite(proprio).all():
        raise ValueError("State features must be finite")
    visual = visual.flatten(1)

    # Sorting makes each trajectory contiguous. The padded index table allows one
    # vectorized max over each episode, including episodes of unequal length.
    order = episode_ids.argsort(stable=True)
    database_episodes, lengths = torch.unique_consecutive(episode_ids[order], return_counts=True)
    starts = lengths.cumsum(0) - lengths
    within = torch.arange(int(lengths.max()), device=device)
    valid = within[None, :] < lengths[:, None]
    grouped_columns = (starts[:, None] + within[None, :]).masked_fill(~valid, 0)
    database_visual, database_proprio = visual[order], proprio[order]
    query_columns = order.argsort()
    del visual, proprio
    database_norms = database_proprio.square().sum(dim=1)[None, :]
    database_samples, database_frames = sample_ids[order], frame_ids[order]
    width = len(database_episodes) - 1
    result = {"query_indices": features["sample_indices"].long().cpu()}
    for key in ("neighbor_indices", "neighbor_episode_ids", "neighbor_frame_indices"):
        result[key] = torch.empty(count, width, dtype=torch.long)
    for key in ("similarities", "visual_similarities", "proprio_similarities"):
        result[key] = torch.empty(count, width, dtype=torch.float32)

    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for begin in tqdm(range(0, count, config.query_batch_size), desc="Matching states", unit="batch"):
            end = min(count, begin + config.query_batch_size)
            rows = slice(begin, end)
            queries = query_columns[rows]
            visual_scores, proprio_scores, fused = state_similarities(
                database_visual[queries], database_visual, database_proprio[queries], database_proprio,
                database_norms, num_cameras, config)
            grouped = fused[:, grouped_columns].masked_fill_(~valid[None, :, :], -torch.inf)
            best_scores, best_offsets = grouped.max(dim=-1)
            del grouped
            best_columns = starts[None, :] + best_offsets
            best_scores.masked_fill_(episode_ids[rows, None] == database_episodes[None, :], -torch.inf)
            sorted_scores, ranking = best_scores.sort(dim=1, descending=True, stable=True)
            ranking = ranking[:, :width]
            columns = best_columns.gather(1, ranking)
            result["neighbor_indices"][rows] = database_samples[columns].cpu()
            result["neighbor_episode_ids"][rows] = database_episodes[ranking].cpu()
            result["neighbor_frame_indices"][rows] = database_frames[columns].cpu()
            result["similarities"][rows] = sorted_scores[:, :width].cpu()
            result["visual_similarities"][rows] = visual_scores.gather(1, columns).cpu()
            result["proprio_similarities"][rows] = proprio_scores.gather(1, columns).cpu()
            del visual_scores, proprio_scores, fused
    finally:
        torch.set_float32_matmul_precision(precision)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    return result, {"retrieval_seconds": perf_counter() - start, "device": str(device),
                    "peak_cuda_memory_bytes": peak}


def distribution(values):
    data = values.numpy().reshape(-1)
    if not len(data):
        return {"count": 0}
    quantiles = np.quantile(data, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"count": len(data), "mean": float(data.mean(dtype=np.float64)),
            "std": float(data.std(dtype=np.float64)), "min": float(data.min()),
            **dict(zip(("p05", "p25", "median", "p75", "p95"), map(float, quantiles))),
            "max": float(data.max())}


def retrieval_report(neighbors, query_episodes, config):
    scores = neighbors["similarities"]
    count, width = scores.shape
    candidate_counts = torch.isfinite(scores).sum(dim=1)
    top = neighbors["neighbor_episode_ids"][:, :config.top_k].sort(dim=1).values
    repeated = (top[:, 1:] == top[:, :-1]).any(dim=1)
    own = (neighbors["neighbor_episode_ids"] == query_episodes.cpu()[:, None]).any(dim=1)
    top_distributions = {}
    for k in sorted({1, 10, 20, 50, config.top_k}):
        selected = scores[:, :k]
        top_distributions[f"top_{k}"] = {"effective_k": min(k, width),
                                          "similarity_distribution": distribution(selected),
                                          "rank_k_distribution": distribution(scores[:, k-1]) if width >= k else None}
    return {"query_count": count, "successfully_matched_queries": int((candidate_counts >= config.top_k).sum()),
            "queries_with_any_match": int((candidate_counts > 0).sum()),
            "insufficient_top_k_queries": int((candidate_counts < config.top_k).sum()),
            "candidate_counts_per_query": candidate_counts.tolist(),
            "candidate_count_distribution": distribution(candidate_counts),
            "top_k_distributions": top_distributions,
            "visual_similarity": distribution(neighbors["visual_similarities"]),
            "proprio_similarity": distribution(neighbors["proprio_similarities"]),
            "fused_similarity": distribution(scores),
            "top_k_has_duplicate_episodes": bool(repeated.any()),
            "top_k_queries_with_duplicate_episodes": int(repeated.sum()),
            "has_same_episode_matches": bool(own.any()), "queries_with_same_episode_matches": int(own.sum())}


def run(config):
    start = perf_counter()
    retrieval = RetrievalConfig(**config["retrieval"])
    path, output = Path(config["state_features_path"]), Path(config["output_dir"])
    if output.exists():
        raise FileExistsError(f"Neighbor cache directory already exists: {output}")
    metadata = json.loads(path.with_suffix(".metadata.json").read_text())
    cache = torch.load(path, map_location="cpu", weights_only=True)
    dataset_root = config.get("dataset_root") or metadata["dataset_root"]
    progress_path = config.get("progress_path") or Path(dataset_root) / "boundary_progress_iql.jsonl"
    features, data_report = matching_features(cache, metadata, dataset_root, progress_path, config["action_horizon"])
    del cache
    neighbors, timing = match_states(features, retrieval)
    report = {"state_features_path": str(path.resolve()), "retrieval": asdict(retrieval), **data_report,
              **retrieval_report(neighbors, features["episode_ids"], retrieval), **timing}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "cache"
        staging.mkdir()
        torch.save(neighbors, staging / "state_neighbors.pt")
        report["elapsed_seconds"] = perf_counter() - start
        (staging / "retrieval_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        staging.rename(output)
    print(f"Saved {report['query_count']} queries with {neighbors['similarities'].shape[1]} candidates each to {output}; "
          f"{report['insufficient_top_k_queries']} queries have fewer than {retrieval.top_k} neighbors")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/state_matching.json"))
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    run(apply_overrides(json.loads(args.config.read_text()), args.overrides))


if __name__ == "__main__":
    main()
