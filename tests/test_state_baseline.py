"""Verify Stage 3 against direct progress differences and population statistics."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.nn import functional as F

from awbc_training.estimate_state_baseline import estimate_baseline, main
from awbc_training.match_state_features import RetrievalConfig, matching_features, match_states


@pytest.fixture
def progress_dataset(tmp_path):
    root = tmp_path / "dataset"
    (root / "meta/episodes").mkdir(parents=True)
    (root / "data").mkdir()
    info = {"codebase_version": "v3.0", "fps": 25,
            "features": {"observation.state": {"dtype": "float32", "shape": [1]},
                         "action": {"dtype": "float32", "shape": [1]}}}
    (root / "meta/info.json").write_text(json.dumps(info))
    episodes, rows, labels = [], [], []
    for eid in range(53):
        length = 25 + eid % 4
        episodes.append({"episode_index": eid, "length": length})
        for frame in range(length):
            rows.append({"index": (eid + 1) * 1000 + 2 * frame, "episode_index": eid, "frame_index": frame,
                         "timestamp": frame / 25, "observation.state": [float(eid)], "action": [float(frame)]})
        # Positive, negative and zero increments, with different slopes at frame 10.
        delta = (eid % 7 - 3) * 0.1
        for frame, value in ((0, 0.5), (10, 0.5 + delta * 0.2), (length - 1, 0.5 + delta)):
            labels.append({"episode_index": eid, "relative_frame_index": frame, "progress_raw": value,
                           "progress_used": 1.0})
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta/episodes/episodes.parquet")
    pq.write_table(pa.Table.from_pylist(rows), root / "data/file-000.parquet")
    progress_path = root / "boundary_progress_iql.jsonl"
    progress_path.write_text("\n".join(map(json.dumps, labels)))
    return root, progress_path, rows, episodes


def test_stage2_to_stage3_cli_matches_formula_and_configurable_horizon(progress_dataset, tmp_path):
    root, progress_path, rows, episodes = progress_dataset
    train_ids = list(range(52))
    generator = torch.Generator().manual_seed(21)
    cache = {key: torch.tensor([row[column] for row in rows]) for key, column in (
        ("sample_indices", "index"), ("episode_ids", "episode_index"), ("frame_indices", "frame_index"))}
    cache["visual_features"] = F.normalize(torch.randn(len(rows), 3, 8, generator=generator), dim=-1)
    cache["proprio_features"] = torch.randn(len(rows), 7, generator=generator)
    features, report = matching_features(cache, {"train_episode_ids": train_ids, "val_episode_ids": [52]},
                                         root, progress_path, 40)
    neighbors, _ = match_states(features, RetrievalConfig(device="cpu", query_batch_size=128))
    # Every query has 51 candidates. Stage 3 must read only the first 50, irrespective of their scores.
    assert neighbors["neighbor_indices"].shape[1] == 51
    neighbor_dir = tmp_path / "neighbors"
    neighbor_dir.mkdir()
    path = neighbor_dir / "state_neighbors.pt"
    torch.save(neighbors, path)
    (neighbor_dir / "retrieval_report.json").write_text(json.dumps(report))
    config = json.loads((Path(__file__).parents[1] / "configs/state_baseline.json").read_text())
    assert config["action_horizon"] == 20 and config["top_k"] == 50
    config.update(state_neighbors_path=str(path), output_dir=str(tmp_path / "baselines"))
    config_path = tmp_path / "state_baseline.json"
    config_path.write_text(json.dumps(config))

    for horizon in (20, 5):
        output = tmp_path / f"baselines_h{horizon}"
        main(["--config", str(config_path), "--set", f"action_horizon={horizon}", "--set", f"output_dir={output}"])
        result = torch.load(output / "state_baselines.pt", weights_only=True)
        summary = json.loads((output / "baseline_report.json").read_text())

        # Independent piecewise-linear formula for all eligible training states.
        lookup, ends = {}, {}
        for eid in train_ids:
            last = episodes[eid]["length"] - 1
            delta = (eid % 7 - 3) * 0.1

            def progress(frame):
                if frame <= 10:
                    return 0.5 + delta * 0.2 * frame / 10
                return 0.5 + delta * 0.2 + delta * 0.8 * (frame - 10) / (last - 10)

            for frame in range(last):
                sample = (eid + 1) * 1000 + 2 * frame
                end = min(frame + horizon, last)
                lookup[sample] = progress(end) - progress(frame)
                ends[sample] = end
        queries = neighbors["query_indices"].tolist()
        expected_deltas = torch.tensor([lookup[index] for index in queries], dtype=torch.float64)
        all_deltas = np.array([[lookup[index] for index in row] for row in neighbors["neighbor_indices"].tolist()])
        selected = all_deltas[:, :50]
        expected_baseline = torch.from_numpy(selected.mean(axis=1))
        expected_std = torch.from_numpy(np.sqrt(((selected - selected.mean(axis=1, keepdims=True)) ** 2).mean(axis=1)))
        torch.testing.assert_close(result["query_indices"], neighbors["query_indices"])
        torch.testing.assert_close(result["progress_deltas"], expected_deltas, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(result["baseline"], expected_baseline, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(result["local_std"], expected_std, atol=1e-12, rtol=1e-12)
        assert result["end_frame_indices"].tolist() == [ends[index] for index in queries]
        assert np.any(np.abs(selected.mean(axis=1) - all_deltas.mean(axis=1)) > 1e-6)
        assert summary["action_horizon"] == horizon and summary["matching_action_horizon"] == 40
        assert summary["top_k"] == 50 and summary["standard_deviation_correction"] == 0
        assert min(summary[key] for key in ("positive_progress_deltas", "negative_progress_deltas",
                                            "zero_progress_deltas")) > 0
        assert summary["short_tail_windows"] == sum((result["valid_lengths"] < horizon).tolist())


def test_constant_neighbors_keep_zero_standard_deviation_and_require_k():
    table = {"sample_indices": torch.tensor([70, 10, 40]), "episode_ids": torch.tensor([7, 1, 4]),
             "frame_indices": torch.zeros(3, dtype=torch.long), "end_frame_indices": torch.ones(3, dtype=torch.long),
             "valid_lengths": torch.ones(3, dtype=torch.long), "progress_deltas": torch.tensor([-0.2] * 3)}
    neighbors = {"query_indices": torch.tensor([10, 40, 70]),
                 "neighbor_indices": torch.tensor([[70, 40], [10, 70], [40, 10]]),
                 "neighbor_episode_ids": torch.tensor([[7, 4], [1, 7], [4, 1]]),
                 "neighbor_frame_indices": torch.zeros(3, 2, dtype=torch.long)}
    result = estimate_baseline(table, neighbors, top_k=2)
    torch.testing.assert_close(result["baseline"], table["progress_deltas"].double())
    torch.testing.assert_close(result["local_std"], torch.zeros(3, dtype=torch.float64))
    with pytest.raises(ValueError, match="at least 50 neighbors"):
        estimate_baseline(table, neighbors)
