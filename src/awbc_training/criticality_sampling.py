"""Align Stage 3 labels once, before generating policy epoch orders."""

import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Subset

from awbc_data.advantage import AdvantageDataset, sample_metadata, window_key
from .advantage import base_dataset


SAMPLING_METRICS = ("sampling/original_critical_ratio", "sampling/expected_critical_ratio",
                    "sampling/actual_critical_ratio", "sampling/critical_multiplier", "sampling/unique_sample_ratio")


def underlying(dataset):
    dataset = base_dataset(dataset)
    while isinstance(dataset, AdvantageDataset):
        dataset = base_dataset(dataset.dataset)
    return dataset


def training_window(dataset, index, horizon):
    while isinstance(dataset, (Subset, AdvantageDataset)):
        index, dataset = dataset.indices[index], dataset.dataset
    return sample_metadata(dataset, index, horizon)


def read_labels(config, dataset, split):
    if not config.labels_path or not config.metadata_path:
        raise ValueError("Criticality sampling requires labels_path and metadata_path")
    metadata_bytes = Path(config.metadata_path).read_bytes()
    metadata = json.loads(metadata_bytes)
    for key in ("train_episodes", "val_episodes"):
        if metadata["split"][key] != split[key]:
            raise ValueError(f"Criticality split mismatch: {key}")
    for name, expected in (("action_horizon", dataset.action_horizon), ("train_stride", dataset.stride)):
        if type(metadata.get(name)) is not int or metadata[name] != expected:
            raise ValueError(f"Criticality {name} must match policy {expected}")

    content = Path(config.labels_path).read_bytes()
    labels = {}
    episodes = set(split["train_episodes"])
    for line in content.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not all(k in row for k in ("trajectory_id", "start_timestep", "action_horizon")):
            raise ValueError("Invalid criticality window key")
        key = window_key(row)
        eid, start, horizon = key
        if (any(type(v) is not int for v in key) or eid not in episodes or horizon != dataset.action_horizon
                or start < 0 or start % dataset.stride or type(row.get("is_critical")) is not bool):
            raise ValueError(f"Invalid criticality label at {key}")
        if key in labels:
            raise ValueError(f"Duplicate criticality label at {key}")
        length = min(horizon, len(dataset.source.rows[eid]["action"]) - 1 - start)
        if (length <= 0 or type(row.get("valid_length")) is not int or row["valid_length"] != length
                or type(row.get("end_timestep")) is not int or row["end_timestep"] != start + length):
            raise ValueError(f"Criticality valid_length or end_timestep mismatch at {key}")
        labels[key] = row["is_critical"]
    return labels, metadata, hashlib.sha256(content).hexdigest(), hashlib.sha256(metadata_bytes).hexdigest()


class CriticalitySampling:
    def __init__(self, config, train, split):
        dataset = underlying(train)
        labels, metadata, digest, metadata_digest = read_labels(config, dataset, split)
        flags = []
        order = hashlib.sha256()
        for index in range(len(train)):
            row = training_window(train, index, dataset.action_horizon)
            key = window_key(row)
            if key not in labels:
                raise ValueError(f"Missing criticality label at {key}")
            flags.append(labels[key])
            order.update(row["sample_id"].encode())
        if len(labels) != metadata["record_count"] or digest != metadata["labels_sha256"]:
            raise ValueError("Criticality record count or labels_sha256 differs from Stage 3 metadata")
        self.fingerprint = {"labels": digest, "metadata": metadata_digest, "order": order.hexdigest()}
        self.mask = torch.tensor(flags, dtype=torch.bool)
        self.multiplier = config.critical_multiplier
        self.weights = torch.ones(len(flags), dtype=torch.float64)
        self.weights[self.mask] = self.multiplier
        self.count = int(self.mask.sum())
        if not flags:
            raise ValueError("Criticality sampling requires training windows")
        self.original = self.count / len(flags)
        weighted_count = self.multiplier * self.original
        self.expected = weighted_count / (weighted_count + (1 - self.original))

    def log_summary(self, logger):
        logger.info("Total Training Chunks=%d Critical Chunks=%d Non-critical Chunks=%d "
                    "Original Critical Ratio=%.6f Critical Multiplier=%g Expected Critical Sampling Ratio=%.6f",
                    len(self.mask), self.count, len(self.mask)-self.count, self.original, self.multiplier, self.expected)

    def metrics(self, batches, cursor):
        # Replaying the consumed prefix also accounts for draws before a mid-epoch resume.
        draws = [i for batch in batches[:cursor] for i in batch]
        return {"sampling/original_critical_ratio": self.original,
                "sampling/expected_critical_ratio": self.expected,
                "sampling/critical_multiplier": self.multiplier,
                "sampling/actual_critical_ratio": int(self.mask[draws].sum()) / len(draws),
                "sampling/unique_sample_ratio": len(set(draws)) / len(self.mask)}
