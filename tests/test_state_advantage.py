"""Check Stage 4 formulas, export alignment, and both policy label selections."""

import json

import torch
from torch.nn import functional as F

from awbc_data import ChunkDataset, DatasetSource
from awbc_training.advantage import prepare_advantage_datasets
from awbc_training.config import AdvantageWeightingConfig
from awbc_training.estimate_state_baseline import main as baseline_main
from awbc_training.export_state_advantage import compute_advantages, main
from awbc_training.match_state_features import RetrievalConfig, matching_features, match_states
from test_state_baseline import progress_dataset


def test_both_advantage_formulas_and_std_floor():
    delta = torch.tensor([0.2, 0.12, 0.1, 0.03, -0.02, 0.015, 0.01, 0.04], dtype=torch.float64)
    value = torch.tensor([0.15, 0.06, 0.09, 0.01, 0.06, 0.01, 0.02, 0.04], dtype=torch.float64)
    std = torch.tensor([0.1, 0.03, 0.02, 0.005, 0.04, 0., 0.002, 0.], dtype=torch.float64)
    raw, normalized = compute_advantages(delta, value, std)
    torch.testing.assert_close(raw, torch.tensor([0.05, 0.06, 0.01, 0.02, -0.08, 0.005, -0.01, 0.],
                                                dtype=torch.float64), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(normalized, torch.tensor([0.5, 2., 0.5, 4., -2., 1., -2., 0.], dtype=torch.float64),
                               atol=1e-12, rtol=1e-12)
    _, changed = compute_advantages(delta, value, std, sigma_min=0.01)
    torch.testing.assert_close(changed, raw / std.clamp_min(0.01))


def test_stage4_export_and_policy_select_both_fields(progress_dataset, tmp_path):
    root, progress_path, rows, _ = progress_dataset
    train_ids = list(range(52))
    generator = torch.Generator().manual_seed(23)
    cache = {key: torch.tensor([row[column] for row in rows]) for key, column in (
        ("sample_indices", "index"), ("episode_ids", "episode_index"), ("frame_indices", "frame_index"))}
    cache["visual_features"] = F.normalize(torch.randn(len(rows), 3, 8, generator=generator), dim=-1)
    cache["proprio_features"] = torch.randn(len(rows), 7, generator=generator)
    features, matching_report = matching_features(cache, {"train_episode_ids": train_ids, "val_episode_ids": [52]},
                                                  root, progress_path, 40)
    neighbors, _ = match_states(features, RetrievalConfig(device="cpu", query_batch_size=128))
    neighbor_dir = tmp_path / "neighbors"
    neighbor_dir.mkdir()
    neighbor_path = neighbor_dir / "state_neighbors.pt"
    torch.save(neighbors, neighbor_path)
    (neighbor_dir / "retrieval_report.json").write_text(json.dumps(matching_report))
    baseline_dir = tmp_path / "baselines"
    baseline_config = tmp_path / "baseline.json"
    baseline_config.write_text(json.dumps({"state_neighbors_path": str(neighbor_path), "action_horizon": 20,
                                           "top_k": 50, "output_dir": str(baseline_dir)}))
    baseline_main(["--config", str(baseline_config)])
    baseline_path = baseline_dir / "state_baselines.pt"
    baselines = torch.load(baseline_path, weights_only=True)

    output = tmp_path / "advantages"
    config = tmp_path / "advantage.json"
    config.write_text(json.dumps({"state_baselines_path": str(baseline_path), "sigma_min": 0.005,
                                  "output_dir": str(output)}))
    main(["--config", str(config)])
    records = [json.loads(line) for line in (output / "advantages.jsonl").read_text().splitlines()]
    metadata = json.loads((output / "advantages.metadata.json").read_text())
    report = json.loads((output / "advantage_report.json").read_text())
    assert len(records) == len(baselines["query_indices"]) == metadata["record_count"]
    assert metadata["window_length"] == 20 and report["action_horizon"] == 20
    assert all(row["neighbor_count"] == 50 for row in records)
    assert [row["sample_index"] for row in records] == baselines["query_indices"].tolist()
    assert [row["end_timestep"] for row in records] == baselines["end_frame_indices"].tolist()
    for index, row in enumerate(records):
        assert abs(row["progress_delta"] - (row["progress_end"] - row["progress_start"])) < 1e-12
        assert abs(row["advantage_raw"] - (row["progress_delta"] - row["local_value"])) < 1e-12
        assert abs(row["advantage_normalized"] - row["advantage_raw"] / max(row["local_std"], 0.005)) < 1e-12
        scores = neighbors["similarities"][index, :50].double()
        assert row["mean_similarity"] == scores.mean().item()
        assert row["min_similarity"] == scores.min().item() and row["max_similarity"] == scores.max().item()

    source = DatasetSource(root)
    stats = source.statistics(train_ids)
    # Labels cover every training start and may also be consumed by a policy with a wider stride.
    train = ChunkDataset(source, train_ids, stats, action_horizon=20, stride=2)
    val = ChunkDataset(source, [52], stats, action_horizon=20)
    records_by_window = {(row["episode_index"], row["frame_index"]): row for row in records}
    fields = ("advantage_raw", "advantage_normalized")
    fingerprints = []
    for field in fields:
        settings = AdvantageWeightingConfig(enabled=True, normalization="none", advantage_field=field,
                                             labels_path=str(output / "advantages.jsonl"),
                                             metadata_path=str(output / "advantages.metadata.json"))
        weighted, unweighted_val, weighting, provenance = prepare_advantage_datasets(train, val, settings, 20)
        expected = torch.tensor([records_by_window[eid, start][field] for eid, start, _ in train.samples])
        torch.testing.assert_close(weighted.advantages, expected)
        torch.testing.assert_close(weighting.log_weights(weighted.advantages), expected)
        assert unweighted_val is val
        assert provenance["advantage_field"] == field
        fingerprints.append(provenance["fingerprint"])
    assert fingerprints[0] != fingerprints[1]
