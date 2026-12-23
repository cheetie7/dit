from dataclasses import asdict
import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from awbc_data.advantage import AdvantageDataset, PrecomputedAdvantageProvider, sample_metadata, window_key, window_metadata
from awbc_data.dataset import ROBOMETER_CHUNK_SIZE, action_windows
from awbc_data.iql_dense import load_progress
from awbc_data.state import action_selection, state_selection
from awbc_models.advantage_weighting import AdvantageNormalizer, AdvantageWeighting
from awbc_models.dense_awbc_weighting import DenseAWBCWeighting


def base_dataset(dataset):
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset


def load_advantage_metadata(source, config):
    """Read an explicit sidecar or the existing, already-scored RoboMeter export."""
    path = Path(config.metadata_path) if config.metadata_path else source.root / "labeling/advantage_metadata.json"
    if config.metadata_path or path.is_file():
        return json.loads(path.read_text()), None
    summary_path = source.root / "labeling/summary.json"
    labels_path = source.root / "labeling/chunk_advantages.jsonl"
    if config.labels_path or not source.has_advantage or not summary_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError(f"Advantage metadata not found: {path}. Provide advantage_weighting.metadata_path; "
                                "automatic metadata loading requires an annotated RoboMeter export with summary.json and chunk_advantages.jsonl")
    summary = json.loads(summary_path.read_text())
    rows = [json.loads(line) for line in labels_path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("The RoboMeter export contains no chunk labels")
    for row in rows:
        divisor = row['advantage_divisor']
        if divisor not in (1, 2) or divisor != row['chunks_in_group']:
            raise ValueError(f"Unexpected RoboMeter group definition at {row['chunk_id']}")
        expected = (row['progress_end']-row['progress_start'])/divisor
        if not math.isclose(row['advantage'], expected, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f"Stored advantage does not match the declared progress-increment formula at {row['chunk_id']}")
        if row.get('terminal_progress_forced') and row['progress_end'] != 1.:
            raise ValueError(f"Forced terminal progress must be 1 at {row['chunk_id']}")
    horizons = {row['target_chunk_length'] for row in rows}
    if len(horizons) != 1:
        raise ValueError("RoboMeter export mixes different action horizons")
    metadata = {
        'source': 'robometer', 'semantics': 'progress_increment_proxy',
        'model_name': Path(summary['model_path']).name, 'model_path_recorded': summary['model_path'],
        'model_version': summary.get('model_version'), 'checkpoint_hash': summary.get('checkpoint_hash'),
        'label_generation_date': summary.get('label_generation_date'),
        'training_trajectory_ids': summary.get('training_trajectory_ids'),
        'evaluation_trajectory_ids': sorted({row['episode_index'] for row in rows}),
        'window_length': horizons.pop(), 'sampling_frequency': source.fps,
        'advantage_definition': 'Stored advantage=(progress_end-progress_start)/chunks_in_group; '
                                'paired 10-step chunks share the group delta; singleton tail receives the full delta. '
                                'Terminal progress is 1 where terminal_progress_forced=true; negatives are retained. '
                                'Progress-increment proxy, not Q-V.',
        'metadata_origin': 'labeling/summary.json + labeling/chunk_advantages.jsonl',
        'provenance_reviewed': False,
    }
    return metadata, labels_path


def step_robometer_records(provider, windows, transition_counts):
    """Sum uniformly distributed chunk labels over each window's valid actions."""
    prefixes = {
        episode: (np.zeros(count + 1, dtype=np.float64), np.zeros(count + 1, dtype=np.int64))
        for episode, count in transition_counts.items()
    }
    for chunk in provider.records.values():
        values, labeled = prefixes[chunk["trajectory_id"]]
        start, end = chunk["start_timestep"], chunk["end_timestep"]
        values[start + 1:end + 1] = float(chunk["advantage"]) / (end - start)
        labeled[start + 1:end + 1] = 1
    for values, labeled in prefixes.values():
        np.cumsum(values, out=values)
        np.cumsum(labeled, out=labeled)

    for window in windows:
        values, labeled = prefixes[window["trajectory_id"]]
        start, end = window["start_timestep"], window["end_timestep"]
        if labeled[end] - labeled[start] == end - start:
            yield {**window, "advantage": float(values[end] - values[start])}


def sum_robometer_labels(provider, windows, horizon, *, train_stride=None, transition_counts=None):
    """Combine validated RoboMeter labels into one scalar per policy window."""
    if transition_counts is None:
        records = []
        for window in windows:
            episode = window["trajectory_id"]
            starts = range(window["start_timestep"], window["end_timestep"], ROBOMETER_CHUNK_SIZE)
            components = [provider.records.get((episode, start, ROBOMETER_CHUNK_SIZE)) for start in starts]
            if all(row is not None for row in components):
                records.append({**window, "advantage": math.fsum(float(row["advantage"]) for row in components)})
        method = "sum"
        definition = "Sum the stored advantages of consecutive 10-step chunks covering real actions in the policy window. "
    else:
        records = step_robometer_records(provider, windows, transition_counts)
        method = "uniform_per_valid_step_sum"
        definition = (
            "Divide each stored chunk advantage by its number of valid actions, then sum the shares "
            "of the valid actions covered by the policy window. "
        )
    metadata = {
        **provider.metadata,
        "window_length": horizon,
        "advantage_definition": f"{definition}Base label: {provider.metadata['advantage_definition']}",
        "aggregation": {
            "method": method,
            "base_window_length": ROBOMETER_CHUNK_SIZE,
            "base_provider_fingerprint": provider.fingerprint,
            "window_stride": horizon if train_stride is None else train_stride,
        },
    }
    if train_stride is not None and train_stride != horizon:
        metadata["aggregation"]["validation_window_stride"] = horizon
    return PrecomputedAdvantageProvider(records, metadata)


def prepare_advantage_datasets(train, val, config, horizon):
    if not config.enabled:
        raise ValueError("awr_fm requires advantage_weighting.enabled=true")
    if horizon <= 0:
        raise ValueError("AWR-FM action_horizon must be positive")
    full_train, full_val = base_dataset(train), base_dataset(val)
    source = full_train.source
    metadata, exported_labels = load_advantage_metadata(source, config)
    if metadata["source"] == "state_matching":
        return prepare_state_advantage_datasets(train, val, config, horizon, metadata)
    if config.advantage_field != "advantage":
        raise ValueError("advantage_field selection requires a state-matching Advantage export")
    train_stride = getattr(full_train, "stride", horizon)
    robometer_base = (metadata["source"], metadata["semantics"], metadata["window_length"]) == (
        "robometer", "progress_increment_proxy", ROBOMETER_CHUNK_SIZE
    )
    if not robometer_base and horizon % ROBOMETER_CHUNK_SIZE:
        raise ValueError("AWR-FM action_horizon must be a multiple of 10 unless using RoboMeter step aggregation")
    if not metadata.get('model_version') or metadata.get('training_trajectory_ids') is None:
        logging.getLogger(__name__).warning('Advantage provenance is incomplete: exact model version or estimator training range '
                                          'is unknown; preserving unknown fields in advantage_provenance.json')
    provider = (PrecomputedAdvantageProvider.from_file(config.labels_path, metadata) if config.labels_path
                else PrecomputedAdvantageProvider.from_robometer_dataset(source, metadata))
    if any(getattr(dataset, "action_horizon", horizon) != horizon for dataset in (full_train, full_val)):
        raise ValueError("Dataset window horizon must match the AWR-FM policy horizon")
    windows = [sample_metadata(dataset, index, horizon) for dataset in (full_train, full_val) for index in range(len(dataset))]
    base_windows = windows
    aggregate = metadata["window_length"] != horizon or (robometer_base and train_stride != horizon)
    step_aggregation = horizon % ROBOMETER_CHUNK_SIZE != 0 or train_stride % ROBOMETER_CHUNK_SIZE != 0
    if aggregate:
        if not robometer_base:
            raise ValueError("Label horizon must match policy horizon unless summing 10-step RoboMeter progress-increment labels")
        transition_counts = {
            episode: len(source.rows[episode]["action"]) - 1
            for episode in (*full_train.episode_ids, *full_val.episode_ids)
        }
        base_windows = [
            window_metadata(episode, start, length)
            for episode, count in transition_counts.items()
            for start, length in action_windows(count, ROBOMETER_CHUNK_SIZE)
        ]
    coverage = provider.validate_windows(base_windows, source.fps, config.missing_label_policy)
    if exported_labels is not None:
        exported = PrecomputedAdvantageProvider.from_file(exported_labels, metadata)
        exported.validate_windows(base_windows, source.fps, config.missing_label_policy)
        if set(exported.records) != set(provider.records) or any(
                not math.isclose(row['advantage'], exported.records[key]['advantage'], rel_tol=1e-6, abs_tol=1e-8)
                for key, row in provider.records.items()):
            raise ValueError('RoboMeter JSONL labels do not match Parquet annotations')
    if aggregate:
        provider = sum_robometer_labels(
            provider, windows, horizon, train_stride=train_stride,
            transition_counts=transition_counts if step_aggregation else None,
        )
        coverage = {**provider.validate_windows(windows, source.fps, config.missing_label_policy),
                    "base": coverage}
    fit_records = [provider.get_record(sample_metadata(full_train, index, horizon))
                   for index in range(len(full_train))
                   if (full_train.samples[index][0], full_train.samples[index][1], horizon) in provider.records]
    weighting, stats = fit_weighting(provider, fit_records, full_train.episode_ids, config)
    report = {**provider.provenance_report(full_train.episode_ids, full_val.episode_ids),
              "coverage": coverage, "statistics": stats, "normalization_mode": config.normalization}
    return AdvantageDataset(train, provider, horizon, config.missing_label_policy), val, weighting, report


def prepare_state_advantage_datasets(train, val, config, horizon, metadata):
    """Consume Stage 4 labels at their own scale, with ordinary unweighted validation."""
    full_train, full_val = base_dataset(train), base_dataset(val)
    source = full_train.source
    field = config.advantage_field
    if field not in ("advantage_raw", "advantage_normalized") or field not in metadata["advantage_fields"]:
        raise ValueError("Select advantage_weighting.advantage_field=advantage_raw or advantage_normalized")
    if config.normalization != "none":
        raise ValueError("State-conditioned advantages require advantage_weighting.normalization=none")
    if not config.labels_path:
        raise ValueError("State-conditioned advantages require advantage_weighting.labels_path")
    if metadata["window_length"] != horizon or full_train.action_horizon != horizon:
        raise ValueError("State-matching Advantage horizon must match the policy action_horizon")
    if set(metadata["training_trajectory_ids"]) != set(full_train.episode_ids):
        raise ValueError("State-matching Advantage training trajectories must match the policy split")
    selected_metadata = {**metadata, "selected_advantage_field": field,
                         "advantage_definition": metadata["advantage_fields"][field]}
    provider = PrecomputedAdvantageProvider.from_file(config.labels_path, selected_metadata, advantage_field=field)
    # Validate the complete exported stride-one table; a policy may use a subset of these windows.
    windows = [window_metadata(eid, start, length, horizon) for eid in full_train.episode_ids
               for start, length in action_windows(len(source.rows[eid]["index"]) - 1, horizon, stride=1)]
    coverage = provider.validate_windows(windows, source.fps, config.missing_label_policy)
    if metadata["record_count"] != len(provider.records):
        raise ValueError("State-matching Advantage record count differs from its metadata")
    for (eid, start, _), row in provider.records.items():
        if row["sample_index"] != int(source.rows[eid]["index"][start]):
            raise ValueError("State-matching Advantage global sample index differs from the dataset")
    fitted = AdvantageDataset(full_train, provider, horizon, config.missing_label_policy)
    weighting, stats = fit_weighting(provider, fitted.records, full_train.episode_ids, config)
    report = {**provider.provenance_report(full_train.episode_ids, full_val.episode_ids),
              "coverage": coverage, "statistics": stats, "normalization_mode": config.normalization,
              "advantage_field": field}
    return AdvantageDataset(train, provider, horizon, config.missing_label_policy), val, weighting, report


def fit_weighting(provider, fit_records, train_ids, config):
    stats = advantage_statistics(provider, fit_records, train_ids)
    if config.statistics_path:
        loaded = json.loads(Path(config.statistics_path).read_text())
        if loaded["provider_fingerprint"] != provider.fingerprint or set(loaded["training_trajectory_ids"]) != set(train_ids):
            raise ValueError("Advantage statistics do not belong to this label version and training split")
        stats = loaded
    weighting = AdvantageWeighting(AdvantageNormalizer(config.normalization, stats["mean"], stats["std"]),
                                   config.beta, config.min_weight, config.max_weight, config.detach_weights)
    return weighting, stats


def advantage_statistics(provider, fit_records, train_ids):
    if not fit_records:
        raise ValueError("No labeled training windows remain after the missing-label policy")
    values = torch.tensor([row["advantage"] for row in fit_records], dtype=torch.float64)
    ids = sorted(row["sample_id"] for row in fit_records)
    return {"mean": values.mean().item(), "std": values.std(correction=0).item(), "count": len(values),
            "training_trajectory_ids": list(train_ids), "provider_fingerprint": provider.fingerprint,
            "sample_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}


def join_iql_advantages(train, config, horizon, split, *, require_dense=False):
    """Join the critic's exact training-window export to the policy training subset."""
    if not config.enabled or not config.labels_path or not config.metadata_path:
        raise ValueError("IQL policy weighting requires advantage_weighting.enabled, labels_path and metadata_path")
    if config.missing_label_policy != "error" or not config.detach_weights:
        raise ValueError("IQL policy weighting requires complete labels and detached weights")
    full_train = base_dataset(train)
    export = json.loads(Path(config.metadata_path).read_text())
    contract = export["data_contract"]
    if require_dense and contract.get("reward_mode") != "dense":
        raise ValueError("iql_dense_awbc requires an Advantage export from a dense IQL critic")
    checkpoint = export["checkpoint"]
    for key, expected in (("action_horizon", horizon), ("train_stride", full_train.stride)):
        if contract[key] != expected:
            raise ValueError(f"IQL critic {key}={contract[key]} differs from policy {key}={expected}; "
                             "re-export IQL labels for the current policy windows")
    policy_state = full_train.source.state_selection
    critic_state = contract.get("state_selection", state_selection(policy_state["raw_state_dim"]))
    if critic_state != policy_state:
        raise ValueError(f"IQL critic state selection {critic_state} differs from policy {policy_state}; "
                         "use the same ordered state_indices for critic and policy")
    policy_actions = full_train.source.action_selection
    critic_actions = contract.get("action_selection", action_selection(policy_actions["raw_action_dim"]))
    if critic_actions != policy_actions:
        raise ValueError(f"IQL critic action selection {critic_actions} differs from policy {policy_actions}; "
                         "use the same ordered action_indices for critic and policy")
    for key in ("train_episodes", "val_episodes", "train_sample_indices", "val_sample_indices"):
        if export["split"][key] != split[key]:
            raise ValueError(f"IQL critic split differs from policy at {key}; re-export for the current split")
    fps = full_train.source.fps
    metadata = {
        "source": "iql", "semantics": "advantage", "window_length": horizon, "sampling_frequency": fps,
        "training_trajectory_ids": split["train_episodes"], "evaluation_trajectory_ids": split["train_episodes"],
        "model_version": checkpoint["sha256"], "advantage_definition": export["advantage_definition"],
        "critic_export": export,
    }
    provider = PrecomputedAdvantageProvider.from_file(config.labels_path, metadata)
    windows = [sample_metadata(train, index, horizon) for index in range(len(train))]
    coverage = provider.validate_windows(windows, fps)
    for window in windows:
        record = provider.get_record(window)
        expected_length = window["end_timestep"] - window["start_timestep"]
        length = record.get("valid_length")
        if type(length) is not int or length != expected_length:
            raise ValueError(f"IQL valid_length={length!r} at {window_key(window)}; expected {expected_length}")
    if export["record_count"] != coverage["label_count"]:
        raise ValueError("IQL label count differs from the critic export metadata")
    dataset = AdvantageDataset(train, provider, horizon)
    report = {**provider.provenance_report(split["train_episodes"], split["val_episodes"]),
              "coverage": coverage, "critic_checkpoint": checkpoint}
    return dataset, provider, report


def prepare_iql_advantage_dataset(train, config, horizon, split):
    dataset, provider, report = join_iql_advantages(train, config, horizon, split)
    weighting, stats = fit_weighting(provider, dataset.records, split["train_episodes"], config)
    report.update(statistics=stats, normalization_mode=config.normalization, weight_configuration=asdict(config))
    return dataset, weighting, report


def prepare_dense_awbc_dataset(train, labels, config, horizon, split):
    dataset, provider, report = join_iql_advantages(train, labels, horizon, split, require_dense=True)
    if not config.progress_path:
        raise ValueError("iql_dense_awbc requires dense_awbc.progress_path")
    potentials, progress_sha256 = load_progress(config.progress_path, base_dataset(train).source)
    deltas = [potentials[row["trajectory_id"]][row["end_timestep"]]
              - potentials[row["trajectory_id"]][row["start_timestep"]] for row in dataset.records]
    weighting = DenseAWBCWeighting([row["advantage"] for row in dataset.records], deltas, config)
    report.update(statistics=advantage_statistics(provider, dataset.records, split["train_episodes"]),
                  normalization_mode="none", weight_configuration=asdict(config), progress_sha256=progress_sha256)
    return dataset, weighting, report


def training_forward(policy, batch, weighting=None, **pair):
    if weighting is None:
        output = policy(batch, **pair)
    else:
        weights = weighting(batch["advantage"])
        output = policy(batch, sample_weight=weights, **pair)
        output["advantage"] = batch["advantage"]
    lengths = output.get("valid_action_count")
    output["unweighted_loss"] = (output["loss"] if weighting is None else
                                 (output["per_sample_loss"] * lengths).sum() / lengths.sum())
    output["weighted_loss"] = output["loss"]
    return output
