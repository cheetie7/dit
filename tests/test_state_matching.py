"""Compare Stage 2 with an independent exact reference and exercise its CLI."""

import json
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.nn import functional as F

from awbc_training.match_state_features import RetrievalConfig, main, match_states, matching_features, retrieval_report
from test_awbc_data import root


def synthetic_features(episode_ids, seed=7):
    rng = torch.Generator().manual_seed(seed)
    count = len(episode_ids)
    return {"visual_features": F.normalize(torch.randn(count, 3, 8, generator=rng), dim=-1),
            "proprio_features": torch.randn(count, 7, generator=rng),
            "episode_ids": torch.tensor(episode_ids), "frame_indices": torch.arange(count) % 3,
            "sample_indices": 100 + 3 * torch.arange(count)}


@pytest.mark.parametrize("batch_size,device", [
    (1, "cpu"), (17, "cpu"), (512, "cpu"),
    pytest.param(512, "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_exact_matching_agrees_with_independent_formula(batch_size, device):
    features = synthetic_features([eid for eid in range(55) for _ in range(1 + eid % 3)])
    order = torch.randperm(len(features["episode_ids"]), generator=torch.Generator().manual_seed(2))
    features = {key: value[order] for key, value in features.items()}
    config = RetrievalConfig(device=device, query_batch_size=batch_size)
    result, _ = match_states(features, config)
    visual = features["visual_features"].double().numpy()
    proprio = features["proprio_features"].double().numpy()
    episodes = features["episode_ids"].tolist()
    for query, episode in enumerate(episodes):
        # Evaluate the original equations using direct differences and separate per-camera dots.
        best = {}
        for candidate, other in enumerate(episodes):
            if other == episode:
                continue
            sv = float(np.mean((1 + (visual[query] * visual[candidate]).sum(axis=1)) / 2))
            sp = math.exp(-float(np.mean((proprio[query] - proprio[candidate]) ** 2)) / 2)
            score = 0.5 * sv + 0.5 * sp
            if other not in best or score > best[other][0]:
                best[other] = (score, candidate, sv, sp)
        expected = sorted(best.values(), key=lambda row: -row[0])
        columns = [row[1] for row in expected]
        torch.testing.assert_close(result["neighbor_indices"][query], features["sample_indices"][columns])
        torch.testing.assert_close(result["neighbor_episode_ids"][query], features["episode_ids"][columns])
        torch.testing.assert_close(result["neighbor_frame_indices"][query], features["frame_indices"][columns])
        for key, index in (("similarities", 0), ("visual_similarities", 2), ("proprio_similarities", 3)):
            torch.testing.assert_close(result[key][query], torch.tensor([row[index] for row in expected]),
                                       atol=2e-6, rtol=2e-6)
    count = len(episodes)
    assert result["neighbor_indices"].shape == (count, 54)
    report = retrieval_report(result, features["episode_ids"], config)
    assert report["successfully_matched_queries"] == count
    assert report["insufficient_top_k_queries"] == 0
    assert not report["top_k_has_duplicate_episodes"]
    assert not report["has_same_episode_matches"]
    assert report["top_k_distributions"]["top_50"]["similarity_distribution"]["count"] == count * 50


def test_identical_states_ties_and_insufficient_neighbors():
    features = synthetic_features([9, 4, 4, 2, 9])
    features["visual_features"] = torch.ones(5, 2, 1)
    features["proprio_features"] = torch.zeros(5, 7)
    config = RetrievalConfig(device="cpu", query_batch_size=2)
    result, _ = match_states(features, config)
    assert result["neighbor_episode_ids"][0].tolist() == [2, 4]
    assert result["neighbor_indices"][0].tolist() == [109, 103]
    torch.testing.assert_close(result["similarities"], torch.ones(5, 2))
    report = retrieval_report(result, features["episode_ids"], config)
    assert report["candidate_counts_per_query"] == [2] * 5
    assert report["successfully_matched_queries"] == 0
    assert report["insufficient_top_k_queries"] == 5


def test_matching_with_real_feature_dimensions_and_episode_count():
    episodes = torch.arange(270).repeat_interleave(2)
    features = synthetic_features(episodes.tolist())
    features["visual_features"] = F.normalize(
        torch.randn(540, 3, 384, generator=torch.Generator().manual_seed(13)), dim=-1)
    config = RetrievalConfig(device="cpu")
    result, _ = match_states(features, config)
    assert result["neighbor_indices"].shape == (540, 269)
    assert (result["similarities"][:, 1:] <= result["similarities"][:, :-1]).all()
    torch.testing.assert_close(result["similarities"],
                               0.5 * result["visual_similarities"] + 0.5 * result["proprio_similarities"])
    report = retrieval_report(result, episodes, config)
    assert report["successfully_matched_queries"] == 540
    assert not report["top_k_has_duplicate_episodes"]
    assert not report["has_same_episode_matches"]


def test_missing_progress_excludes_only_windows_without_both_boundaries(root):
    path = root / "partial_progress.jsonl"
    path.write_text("\n".join(json.dumps({"episode_index": episode, "relative_frame_index": frame,
                                         "progress_raw": frame / 13})
                               for episode, last in ((0, 13), (1, 5)) for frame in (0, last)))
    features = synthetic_features([0] * 14 + [1] * 14)
    features["sample_indices"] = torch.arange(28)
    features["frame_indices"] = torch.arange(14).repeat(2)
    selected, report = matching_features(features, {"train_episode_ids": [0, 1], "val_episode_ids": []},
                                         root, path, action_horizon=4)
    assert selected["sample_indices"].tolist() == list(range(13)) + [14, 15]
    assert report["excluded_train_windows"] == 11
    assert report["eligible_episode_ids"] == [0, 1]


def test_cli_excludes_validation_and_terminal_frames(root, tmp_path):
    # Add a third episode with non-contiguous global IDs; no video decoding is needed in Stage 2.
    episode_path = root / "meta/episodes/episodes.parquet"
    episodes = pq.read_table(episode_path).to_pylist()
    episodes.append({**episodes[0], "episode_index": 2, "dataset_from_index": 100, "dataset_to_index": 114})
    pq.write_table(pa.Table.from_pylist(episodes), episode_path)
    data_path = root / "data/chunk-000"
    original = [row for path in sorted(data_path.glob("*.parquet")) for row in pq.read_table(path).to_pylist()
                if row["episode_index"] == 0]
    third = [{**row, "episode_index": 2, "index": 100 + row["frame_index"]} for row in original]
    pq.write_table(pa.Table.from_pylist(third), data_path / "file-002.parquet")
    progress_path = root / "boundary_progress_iql.jsonl"
    progress_path.write_text("\n".join(json.dumps({"episode_index": eid, "relative_frame_index": frame,
                                                  "progress_raw": value})
                                        for eid in (0, 2) for frame, value in ((0, 0.2), (13, 0.9))))
    features = synthetic_features([eid for eid in range(3) for _ in range(14)])
    features["sample_indices"] = torch.tensor(list(range(28)) + list(range(100, 114)))
    features["frame_indices"] = torch.arange(14).repeat(3)
    order = torch.randperm(42, generator=torch.Generator().manual_seed(5))
    path = tmp_path / "state_features.pt"
    torch.save({key: value[order] for key, value in features.items()}, path)
    path.with_suffix(".metadata.json").write_text(json.dumps({"dataset_root": str(root),
                                                              "train_episode_ids": [2, 0], "val_episode_ids": [1]}))

    output = tmp_path / "neighbors"
    config = {"state_features_path": str(path), "output_dir": str(output), "action_horizon": 40,
              "retrieval": {"device": "cpu", "query_batch_size": 5}}
    config_path = tmp_path / "state_matching.json"
    config_path.write_text(json.dumps(config))
    main(["--config", str(config_path)])
    result = torch.load(output / "state_neighbors.pt", weights_only=True)
    report = json.loads((output / "retrieval_report.json").read_text())
    assert result["query_indices"].tolist() == list(range(13)) + list(range(100, 113))
    assert result["neighbor_indices"].shape == (26, 1)
    assert result["neighbor_episode_ids"][:, 0].tolist() == [2] * 13 + [0] * 13
    assert torch.isin(result["neighbor_indices"], result["query_indices"]).all()
    assert result["neighbor_frame_indices"].max() == 12
    assert report["query_count"] == 26
    assert report["insufficient_top_k_queries"] == 26
    assert not report["has_same_episode_matches"]
    assert report["peak_cuda_memory_bytes"] is None
    assert report["progress_sha256"]
