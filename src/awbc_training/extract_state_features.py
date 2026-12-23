"""Cache all frame-level state features for a LeRobot v3 dataset."""

import argparse
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tqdm.auto import tqdm

from awbc_data import DatasetSource
from awbc_data.state_frames import episode_images
from awbc_models.dinov3_encoder import DINOv3Encoder, FEATURE_DIM
from .config import DatasetConfig, apply_overrides
from .data import split_episodes
from .runtime import resolve_device


EPSILON = 1e-8


def extract_state_features(config, encoder):
    dataset = DatasetConfig(**config["dataset"])
    source = DatasetSource(dataset.root, state_indices=dataset.state_indices)
    train_ids, val_ids, _, _ = split_episodes(source, dataset)
    episode_ids = sorted(source.rows)
    rows = [source.rows[eid] for eid in episode_ids]
    states = torch.from_numpy(np.concatenate([source.select_state(row["observation.state"]) for row in rows]))
    stats = source.statistics(train_ids)["observation.state"]
    mean = torch.tensor(stats["mean"], dtype=torch.float32)
    std = torch.tensor(stats["std"], dtype=torch.float32)
    proprio = torch.where(std > EPSILON, (states - mean) / (std + EPSILON), 0.)

    count = len(states)
    num_cameras = len(source.cameras)
    batch_size = config["extraction"]["batch_size"]
    if batch_size <= 0 or not num_cameras:
        raise ValueError("Extraction requires a positive batch_size and at least one camera")
    frames_per_batch = max(1, batch_size // num_cameras)
    visual = torch.empty(count, num_cameras, FEATURE_DIM, dtype=torch.float32)
    offset = 0
    for eid in tqdm(episode_ids, desc="Extracting state features", unit="episode"):
        frames = episode_images(source, eid)
        for batch in iter(lambda: list(islice(frames, frames_per_batch)), []):
            images = [image for frame in batch for image in frame]
            features = torch.cat([encoder.encode(images[start:start + batch_size])
                                  for start in range(0, len(images), batch_size)])
            visual[offset:offset + len(batch)] = features.reshape(len(batch), num_cameras, FEATURE_DIM)
            offset += len(batch)
    if offset != count or not torch.isfinite(visual).all() or not torch.isfinite(proprio).all():
        raise ValueError("Extracted features must cover every frame and contain finite values")

    cache = {
        "visual_features": visual,
        "proprio_features": proprio,
        "episode_ids": torch.from_numpy(np.concatenate([row["episode_index"] for row in rows])).long(),
        "frame_indices": torch.from_numpy(np.concatenate([row["frame_index"] for row in rows])).long(),
        "sample_indices": torch.from_numpy(np.concatenate([row["index"] for row in rows])).long(),
        "proprio_mean": mean,
        "proprio_std": std,
    }
    state_names = source.info["features"]["observation.state"].get("names")
    indices = source.state_selection["state_indices"]
    if state_names is not None and indices is not None:
        state_names = [state_names[index] for index in indices]
    metadata = {
        "dataset_root": str(source.root),
        "total_frames": count,
        "total_episodes": len(episode_ids),
        "fps": source.fps,
        "camera_names": list(source.cameras),
        "camera_shapes": {name: source.info["features"][name].get("shape") for name in source.cameras},
        "state_selection": source.state_selection,
        "state_names": state_names,
        "train_episode_ids": train_ids,
        "val_episode_ids": val_ids,
        "train_frames": sum(len(source.rows[eid]["index"]) for eid in train_ids),
        "val_frames": sum(len(source.rows[eid]["index"]) for eid in val_ids),
        "split_seed": dataset.split_seed,
        "stratify_key": dataset.stratify_key,
        "val_fraction": dataset.val_fraction,
        "frame_order": "episode_index, frame_index",
        "includes_terminal_frames": True,
        "sample_indices": "dataset global index",
        "visual_shape": list(visual.shape),
        "proprio_shape": list(proprio.shape),
        "feature_dtype": "float32",
        "proprio_normalization": "train-only zscore",
        "epsilon": EPSILON,
    }
    return cache, metadata


def run(config):
    output = Path(config["output_dir"])
    if output.exists():
        raise FileExistsError(f"Feature cache directory already exists: {output}")
    device = resolve_device(config["extraction"]["device"])
    encoder = DINOv3Encoder(**config["vision"], device=device)
    cache, metadata = extract_state_features(config, encoder)
    metadata["vision"] = {
        **config["vision"],
        "model_revision": getattr(encoder.model.config, "_commit_hash", None) or config["vision"].get("revision"),
        "image_mean": list(encoder.processor.image_mean),
        "image_std": list(encoder.processor.image_std),
        "resize_mode": "letterbox",
        "padding_rgb": [0, 0, 0],
        "augmentation": "none",
        "frozen": True,
        "feature": "last_hidden_state CLS",
        "normalization": "L2",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "cache"
        staging.mkdir()
        torch.save(cache, staging / "state_features.pt")
        (staging / "state_features.metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staging.rename(output)
    print(f"Saved {metadata['total_frames']} state features to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/state_features.json"))
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    run(apply_overrides(json.loads(args.config.read_text()), args.overrides))


if __name__ == "__main__":
    main()
