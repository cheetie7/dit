"""End-to-end offline pipeline with real RGB/Parquet IO and a deterministic test encoder."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.nn import functional as F

from awbc_data import ImagePreprocessConfig
from awbc_training import estimate_state_baseline, extract_state_features
from awbc_training.advantage import prepare_advantage_datasets
from awbc_training.config import AdvantageWeightingConfig, DatasetConfig
from awbc_training.data import prepare_datasets
from awbc_training.state_advantage_pipeline import main
from test_awbc_data import root


def test_pipeline_from_dataset_to_policy_labels_with_resume(root, tmp_path, monkeypatch):
    # Add a third episode sharing an existing video segment so the fixture has two train trajectories.
    episode_path = root / "meta/episodes/episodes.parquet"
    episodes = pq.read_table(episode_path).to_pylist()
    episodes.append({**episodes[0], "episode_index": 2, "dataset_from_index": 100, "dataset_to_index": 114})
    pq.write_table(pa.Table.from_pylist(episodes), episode_path)
    data = root / "data/chunk-000"
    original = [row for path in sorted(data.glob("*.parquet")) for row in pq.read_table(path).to_pylist()
                if row["episode_index"] == 0]
    pq.write_table(pa.Table.from_pylist([{**row, "episode_index": 2, "index": 100 + row["frame_index"]}
                                        for row in original]), data / "file-002.parquet")
    progress = root / "boundary_progress_iql.jsonl"
    progress.write_text("\n".join(json.dumps({"episode_index": eid, "relative_frame_index": frame,
                                              "progress_raw": value})
                                    for eid, end in enumerate((0.8, 0.3, 0.9))
                                    for frame, value in ((0, 0.5), (13, end))))

    class TestEncoder:
        initializations = 0

        def __init__(self, **kwargs):
            TestEncoder.initializations += 1
            assert str(kwargs["device"]) == "cpu"
            self.processor = SimpleNamespace(image_mean=[0.5] * 3, image_std=[0.5] * 3)
            self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash="test-encoder"))

        def encode(self, images):
            features = torch.zeros(len(images), 384)
            features[:, 0] = 1.
            features[:, 1] = torch.tensor([np.asarray(image).mean() / 255 for image in images])
            return F.normalize(features, dim=-1)

    monkeypatch.setattr(extract_state_features, "DINOv3Encoder", TestEncoder)
    config = json.loads((Path(__file__).parents[1] / "configs/state_advantage_pipeline.json").read_text())
    assert config["action_horizon"] == 20 and config["retrieval"]["top_k"] == 50
    output = tmp_path / "pipeline"
    config.update(dataset={"root": str(root), "state_indices": [0, 1], "stratify_key": None,
                           "val_fraction": 0.3, "split_seed": 42}, device="cpu", action_horizon=5,
                  vision={"model_name": "test", "image_size": 224}, output_dir=str(output))
    config["extraction"]["batch_size"] = 5
    config["retrieval"].update(top_k=1, query_batch_size=4)
    config_path = tmp_path / "pipeline.json"
    config_path.write_text(json.dumps(config))

    original_baseline = estimate_state_baseline.run

    def interrupted(_):
        raise RuntimeError("test interrupted at Stage 3")

    monkeypatch.setattr(estimate_state_baseline, "run", interrupted)
    with pytest.raises(RuntimeError, match="test interrupted"):
        main(["--config", str(config_path)])
    assert (output / "state_features/state_features.pt").is_file()
    assert (output / "state_neighbors/state_neighbors.pt").is_file()
    assert not (output / "state_baselines").exists()

    monkeypatch.setattr(estimate_state_baseline, "run", original_baseline)
    main(["--config", str(config_path), "--resume"])
    assert TestEncoder.initializations == 1
    directory = output / "advantages"
    labels, metadata_path = directory / "advantages.jsonl", directory / "advantages.metadata.json"
    records = [json.loads(line) for line in labels.read_text().splitlines()]
    metadata = json.loads(metadata_path.read_text())
    assert len(records) == 26
    assert metadata["window_length"] == 5 and metadata["neighbor_count"] == 1
    assert all(row["local_std"] == 0 and row["neighbor_count"] == 1 for row in records)
    assert all(abs(row["advantage_normalized"] - row["advantage_raw"] / 0.005) < 1e-12 for row in records)
    assert json.loads((output / "state_neighbors/retrieval_report.json").read_text())["action_horizon"] == 5
    assert json.loads((output / "state_baselines/baseline_report.json").read_text())["action_horizon"] == 5

    train, val, _, _ = prepare_datasets(DatasetConfig(**config["dataset"], train_stride=1),
                                        ImagePreprocessConfig(size=(24, 32)), action_horizon=5)
    for field in ("advantage_raw", "advantage_normalized"):
        settings = AdvantageWeightingConfig(enabled=True, normalization="none", advantage_field=field,
                                             labels_path=str(labels), metadata_path=str(metadata_path))
        weighted, validation, _, _ = prepare_advantage_datasets(train, val, settings, 5)
        lookup = {(row["episode_index"], row["frame_index"]): row[field] for row in records}
        torch.testing.assert_close(weighted.advantages, torch.tensor([lookup[eid, frame] for eid, frame, _ in train.dataset.samples]))
        assert validation is val

    original_labels = labels.read_bytes()
    main(["--config", str(config_path), "--resume"])
    assert labels.read_bytes() == original_labels and TestEncoder.initializations == 1
    with pytest.raises(ValueError, match="same pipeline configuration"):
        main(["--config", str(config_path), "--resume", "--set", "sigma_min=0.01"])
