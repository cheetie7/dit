import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Subset

from awbc_data import ChunkDataset, ImagePreprocessConfig, RLChunkDataset
from awbc_data.iql_dense import DenseRLChunkDataset, load_progress
from awbc_training.advantage import prepare_iql_advantage_dataset
from awbc_training.config import AdvantageWeightingConfig, DatasetConfig
from awbc_training.data import prepare_datasets
from awbc_training.iql import main as sparse_main, td_target
from awbc_training.iql_dense import main as dense_main
from test_awbc_data import root


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def progress_row(episode, frame, raw):
    return {"episode_index": episode, "relative_frame_index": frame,
            "progress_raw": raw, "progress_used": 1.0}


@pytest.fixture
def trajectory(tmp_path, monkeypatch):
    frames = np.arange(48)
    values = frames.astype(np.float32)[:, None]
    source = SimpleNamespace(has_advantage=False, rows={
        0: {"frame_index": frames, "index": frames, "action": values, "timestamp": frames / 25.0}
    })
    stats = {"action": {"min": [0.], "max": [46.]}}

    def observe(self, episode, frame):
        return {"observation": {"state": torch.tensor([frame], dtype=torch.float32)}}

    monkeypatch.setattr(ChunkDataset, "read_observation", observe)
    rows = [progress_row(0, f, p) for f, p in [(47, 0.3), (20, 0.6), (0, 0.2), (40, 0.4)]]

    def build(stride, *, success=True, end_type="terminated", scale=0.2, clip=0.25, mode="difference"):
        chunks = ChunkDataset(source, [0], stats, action_horizon=10, stride=stride)
        labels = jsonl(tmp_path / "end.jsonl", [
            dict(episode_index=0, success=success, end_type=end_type, end_frame_index=47)
        ])
        base = RLChunkDataset(chunks, labels, gamma=0.9)
        path = jsonl(tmp_path / "progress.jsonl", rows)
        potentials, _ = load_progress(path, source)
        return base, DenseRLChunkDataset(base, potentials, shaping_scale=scale, progress_reward_clip=clip,
                                         progress_reward_mode=mode)

    return source, rows, build


def test_linear_progress_preserves_raw_anchor_values(trajectory, tmp_path):
    source, rows, _ = trajectory
    path = jsonl(tmp_path / "progress.jsonl", rows)
    potentials, fingerprint = load_progress(path, source)
    assert fingerprint == hashlib.sha256(path.read_bytes()).hexdigest()
    values = potentials[0]
    assert values[5] == pytest.approx(0.3)
    assert values[30] == pytest.approx(0.5)
    assert values[45] == pytest.approx(0.4 + (0.3 - 0.4) * 5 / 7)
    assert [values[f] for f in (0, 20, 40, 47)] == [0.2, 0.6, 0.4, 0.3]


@pytest.mark.parametrize(("change", "message"), [
    ("duplicate", "Duplicate progress for episode 0, frame 47"),
    ("nonfinite", "Nonfinite progress for episode 0, frame 20"),
    ("out_of_bounds", r"episode 0, frame 48 is outside \[0, 47\]"),
    ("missing_first", r"Missing progress for episode 0, boundary frames \[0\]"),
    ("missing_last", r"Missing progress for episode 0, boundary frames \[47\]"),
])
def test_invalid_progress(trajectory, tmp_path, change, message):
    source, rows, _ = trajectory
    if change == "duplicate":
        rows.append(rows[0])
    elif change == "nonfinite":
        rows[1]["progress_raw"] = float("inf")
    elif change == "out_of_bounds":
        rows[0]["relative_frame_index"] = 48
    elif change == "missing_first":
        rows.pop(2)
    elif change == "missing_last":
        rows.pop(0)
    with pytest.raises(ValueError, match=message):
        load_progress(jsonl(tmp_path / "progress.jsonl", rows), source)


@pytest.mark.parametrize("stride", [1, 2, 20])
def test_sliding_windows_and_short_tail(trajectory, stride):
    _, _, build = trajectory
    base, dense = build(stride, scale=0.5)
    sample = dense[20 // stride]
    assert sample["frame_index"] == 20 and sample["next_frame_index"] == 30
    assert sample["observation"]["state"] == 20 and sample["next_observation"]["state"] == 30
    assert sample["valid_length"] == 10
    assert sample["reward_dense"].item() == pytest.approx(0.5 - 0.6)
    assert sample["reward_dense"] < 0
    tail = dense[40 // stride]
    assert tail["next_frame_index"] == 47 and tail["valid_length"] == 7
    assert tail["action_is_pad"].tolist() == [False] * 7 + [True] * 3
    assert tail["discount"].item() == pytest.approx(0.9**7)
    assert tail["reward_sparse"].item() == pytest.approx(0.9**6)
    expected = 0.3 - 0.4
    assert tail["reward_dense"].item() == pytest.approx(expected)
    assert tail["reward"].item() == pytest.approx(0.9**6 + 0.5 * expected)
    assert dense.policy_dataset is base.policy_dataset


def test_progress_reward_clips_both_signs_without_discounting(trajectory):
    _, _, build = trajectory
    _, dense = build(1, clip=0.05)
    for index, expected in ((0, 0.05), (20, -0.05)):
        sample = dense[index]
        assert sample["reward_sparse"].item() == 0
        assert sample["reward_dense"].item() == pytest.approx(expected)
        assert sample["reward"].item() == pytest.approx(0.2 * expected)


@pytest.mark.parametrize(("end_type", "mask"), [("terminated", 0), ("truncated", 1)])
def test_end_progress_uses_unclipped_raw_progress_at_the_valid_endpoint(trajectory, end_type, mask):
    _, _, build = trajectory
    _, dense = build(2, end_type=end_type, clip=0.05, mode="end_progress")
    assert dense[10]["reward_dense"].item() == pytest.approx(0.5)  # Interpolated progress at frame 30.
    tail = dense[20]
    assert tail["next_frame_index"] == 47 and tail["valid_length"] == 7
    assert tail["reward_dense"].item() == pytest.approx(0.3)
    sparse = 0.9**6 if end_type == "terminated" else 0.
    assert tail["reward_sparse"].item() == pytest.approx(sparse)
    assert tail["reward"].item() == pytest.approx(sparse + 0.2 * 0.3)
    batch = next(iter(DataLoader(Subset(dense, [20]), batch_size=1)))
    assert td_target(batch, lambda obs: torch.full_like(obs["state"], 2.)).item() == pytest.approx(
        sparse + 0.2 * 0.3 + mask * 0.9**7 * 2.)


@pytest.mark.parametrize(("end_type", "mask"), [("terminated", 0), ("truncated", 1)])
def test_failure_and_truncation_keep_base_flags(trajectory, end_type, mask):
    _, _, build = trajectory
    base, dense = build(2, success=False, end_type=end_type)
    sample = dense[20]
    assert sample["terminated"] == (end_type == "terminated")
    assert sample["truncated"] == (end_type == "truncated")
    assert sample["reward_sparse"] == base[20]["reward"] == 0
    assert sample["bootstrap_mask"] == base[20]["bootstrap_mask"] == mask
    expected = 0.2 * (0.3 - 0.4)
    assert sample["reward"].item() == pytest.approx(expected)
    batch = next(iter(DataLoader(Subset(dense, [20]), batch_size=1)))
    target = td_target(batch, lambda obs: torch.full_like(obs["state"], 2.0))
    assert target.item() == pytest.approx(expected + mask * 0.9**7 * 2.0)


@pytest.mark.parametrize(("mode", "expected"), [("difference", -0.1), ("end_progress", 0.3)])
def test_zero_shaping_matches_sparse_batch_and_td_target(trajectory, mode, expected):
    _, _, build = trajectory
    base, dense = build(2, scale=0, mode=mode)
    indices = [20, 3, 20]
    sparse, shaped = [next(iter(DataLoader(Subset(dataset, indices), batch_size=3))) for dataset in (base, dense)]
    for key, value in sparse.items():
        if isinstance(value, dict):
            for field in value:
                assert torch.equal(value[field], shaped[key][field])
        else:
            assert torch.equal(value, shaped[key])
    value_fn = lambda obs: obs["state"].squeeze(-1)
    assert torch.equal(td_target(sparse, value_fn), td_target(shaped, value_fn))
    assert shaped["reward_dense"][0].item() == pytest.approx(expected)


@pytest.mark.parametrize(("mode", "feature_mode", "reward_mode"), [
    ("shared_frozen", "avg_pool_2x2", "difference"),
    ("separate_trainable", "avg_pool_2x2", "difference"),
    ("separate_trainable", "spatial_softmax", "difference"),
    ("shared_trainable", "avg_pool_1x1", "end_progress"),
])
def test_dense_cli_checkpoint_and_iql_fm_export(root, tmp_path, mode, feature_mode, reward_mode):
    ends = jsonl(tmp_path / "ends.jsonl", [
        dict(episode_index=e, success=e == 0, end_type="terminated", end_frame_index=13) for e in range(2)
    ])
    raw_rows = [progress_row(e, frame, value) for e in range(2) for frame, value in [(0, 0.2), (13, 0.5)]]
    progress = jsonl(tmp_path / "progress.jsonl", raw_rows)
    data_settings = {"root": str(root), "stratify_key": None, "train_stride": 2}
    image_preprocess = {"size": [64, 64] if feature_mode == "spatial_softmax" else [24, 32]}
    common = {
        "dataset": data_settings, "image_preprocess": image_preprocess,
        "labels_path": str(ends), "action_horizon": 4, "num_steps": 1, "batch_size": 2,
        "pretrained": False, "hidden_dims": [8], "device": "cpu",
        "vision_encoder_mode": mode, "vision_feature_mode": feature_mode,
        "logging": {"use_wandb": False, "progress_bar": False},
    }
    config = tmp_path / "dense.json"
    config.write_text(json.dumps({**common, "progress_path": str(progress), "progress_reward_mode": reward_mode}))
    run = tmp_path / "dense"
    dense_main(["train", "--config", str(config), "--run-dir", str(run)])
    checkpoint = run / "checkpoints/latest_checkpoint.pt"
    state = torch.load(checkpoint, weights_only=False)
    assert state["model_config"]["vision_feature_mode"] == feature_mode
    contract = state["data_contract"]
    assert contract["reward_mode"] == "dense"
    if reward_mode == "difference":
        assert contract["reward_definition"] == "discounted_sparse_terminal_success_plus_clipped_progress_difference_v3"
        assert contract["progress_reward_clip"] == 0.25
    else:
        assert contract["reward_definition"] == "discounted_sparse_terminal_success_plus_end_progress_v4"
        assert "progress_reward_clip" not in contract
    assert contract["progress_interpolation"] == "linear_between_raw_labeled_frames"
    assert contract["progress_labels_sha256"] == hashlib.sha256(progress.read_bytes()).hexdigest()
    assert (contract["shaping_scale"], contract["gamma"], contract["action_horizon"], contract["train_stride"]) == (
        0.2, 0.99, 4, 2
    )
    for phase in ("train", "val"):
        log = (run / "metrics.jsonl").read_text()
        assert all(f'"{phase}/{metric}_mean"' in log for metric in ("reward", "reward_sparse", "reward_dense"))
    legacy_checkpoint = tmp_path / "legacy_dense.pt"
    legacy_contract = {**contract, "reward_definition":
                       "discounted_sparse_terminal_success_plus_window_discount_potential_difference_v2"}
    torch.save({"config": state["config"], "model_config": state["model_config"],
                "data_contract": legacy_contract}, legacy_checkpoint)
    mismatch = "Dataset reward_definition differs from the checkpoint"
    with pytest.raises(ValueError, match=mismatch):
        dense_main(["train", "--resume", str(legacy_checkpoint)])
    legacy_output = tmp_path / "legacy_advantages.jsonl"
    with pytest.raises(ValueError, match=mismatch):
        dense_main(["export", "--checkpoint", str(legacy_checkpoint), "--output", str(legacy_output)])
    assert not legacy_output.exists()
    with pytest.raises(ValueError, match="shaping_scale"):
        dense_main(["train", "--resume", str(checkpoint), "--set", "shaping_scale=1.0"])
    other_mode = "end_progress" if reward_mode == "difference" else "difference"
    with pytest.raises(ValueError, match=mismatch):
        dense_main(["train", "--resume", str(checkpoint), "--set", f"progress_reward_mode={other_mode}"])
    if reward_mode == "difference":
        with pytest.raises(ValueError, match="progress_reward_clip"):
            dense_main(["train", "--resume", str(checkpoint), "--set", "progress_reward_clip=0.1"])
    jsonl(progress, [{**raw_rows[0], "progress_raw": 0.1}, *raw_rows[1:]])
    with pytest.raises(ValueError, match="progress_labels_sha256"):
        dense_main(["train", "--resume", str(checkpoint)])
    jsonl(progress, raw_rows)
    dense_main(["train", "--resume", str(checkpoint), "--set", "num_steps=2"])
    assert torch.load(checkpoint, weights_only=False)["global_step"] == 2
    output = run / "advantages.jsonl"
    saved = torch.load(checkpoint, weights_only=False)
    saved["config"]["dataset"]["root"] = "/previous/machine/dataset"
    if reward_mode == "difference":
        saved["config"].pop("progress_reward_mode")  # Existing v3 checkpoints omitted the mode.
    torch.save(saved, checkpoint)
    dense_main(["export", "--checkpoint", str(checkpoint), "--output", str(output),
                "--set", f"dataset.root={root}"])
    metadata_path = output.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text())
    assert metadata["data_contract"]["reward_mode"] == "dense"
    assert metadata["data_contract"]["reward_definition"] == contract["reward_definition"]
    assert metadata["data_contract"].get("progress_reward_clip") == contract.get("progress_reward_clip")
    assert metadata["vision_feature_mode"] == feature_mode
    train, _, _, split = prepare_datasets(
        DatasetConfig(**data_settings), ImagePreprocessConfig(**image_preprocess), action_horizon=4
    )
    settings = AdvantageWeightingConfig(enabled=True, labels_path=str(output), metadata_path=str(metadata_path))
    weighted, _, _ = prepare_iql_advantage_dataset(train, settings, 4, split)
    assert len(weighted) == len(train)
    assert torch.isfinite(weighted.advantages).all()

    config.write_text(json.dumps(common))
    sparse_run = tmp_path / "sparse"
    sparse_main(["train", "--config", str(config), "--run-dir", str(sparse_run)])
    sparse_checkpoint = sparse_run / "checkpoints/latest_checkpoint.pt"
    sparse_state = torch.load(sparse_checkpoint, weights_only=False)
    assert sparse_state["data_contract"].pop("reward_mode") == "sparse"
    torch.save(sparse_state, sparse_checkpoint)  # Legacy sparse checkpoints predate reward_mode.
    sparse_main(["export", "--checkpoint", str(sparse_checkpoint), "--output", str(sparse_run / "advantages.jsonl")])
    with pytest.raises(ValueError, match="reward_mode"):
        dense_main(["train", "--resume", str(sparse_checkpoint)])
