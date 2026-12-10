"""Train an IQL critic and export raw advantages for its training windows."""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from typing import ClassVar

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from awbc_data import ImagePreprocessConfig, RLChunkDataset
from awbc_data.advantage import sample_metadata, window_key
from awbc_data.state import action_selection, state_selection
from awbc_models.iql_critic import IQLCritic, IQLCriticConfig, SpatialVisualEncoder
from .checkpoint import load_best_validation, save_best_validation, save_checkpoint
from .config import DatasetConfig, LoggingConfig, apply_overrides
from .data import prepare_datasets
from .logging import ExperimentLogger
from .runtime import move_batch, resolve_device, restore_rng, rng_state, seed_everything


COUNT_METRICS = ("nonzero_reward_windows", "terminated_windows", "truncated_windows")
MEAN_METRICS = ("q_loss", "v_loss", "q1_mean", "q2_mean", "v_mean", "td_target_mean", "q_abs_diff")
DENSE_REWARD_FIELDS = ("reward_sparse", "reward_dense", "reward")


@dataclass
class IQLConfig:
    reward_mode: ClassVar[str] = "sparse"
    labels_path: str
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    image_preprocess: ImagePreprocessConfig = field(default_factory=ImagePreprocessConfig)
    logging: LoggingConfig = field(default_factory=lambda: LoggingConfig(use_wandb=False, wandb_project="iql-critic"))
    action_horizon: int = 10
    gamma: float = 0.99
    expectile: float = 0.7
    target_update_rate: float = 0.005
    q_learning_rate: float = 3e-4
    v_learning_rate: float = 3e-4
    hidden_dims: tuple[int, ...] = (256, 256)
    pretrained: bool = True
    vision_encoder_mode: str = "shared_frozen"
    vision_feature_mode: str = "avg_pool_2x2"
    seed: int = 42
    num_steps: int = 10_000
    batch_size: int = 16
    num_workers: int = 0
    device: str = "auto"
    validation_interval: int = 1000
    checkpoint_interval: int = 5000
    checkpoint_keep_last_n: int = 5
    output_root: str = "outputs"
    backbone_learning_rate: float = 1e-5

    def __post_init__(self):
        if type(self.checkpoint_keep_last_n) is not int or self.checkpoint_keep_last_n < 0:
            raise ValueError("checkpoint_keep_last_n must be a nonnegative integer")
        rate = self.backbone_learning_rate
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("backbone_learning_rate must be finite and positive")

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        for key, factory in (("dataset", DatasetConfig), ("image_preprocess", ImagePreprocessConfig),
                             ("logging", LoggingConfig)):
            if key in values:
                values[key] = factory(**values[key])
        config = cls(**values)
        config.dataset.root = str(Path(config.dataset.root).resolve())
        config.labels_path = str(Path(config.labels_path).resolve())
        config.hidden_dims = tuple(config.hidden_dims)
        if not 0 < config.expectile < 1 or not 0 < config.target_update_rate <= 1:
            raise ValueError("Expected 0 < expectile < 1 and 0 < target_update_rate <= 1")
        if config.num_steps < 1 or config.batch_size < 1:
            raise ValueError("num_steps and batch_size must be positive")
        return config

    def prepare_rewards(self, train, val):
        return train, val, {}


def expectile_loss(residual, expectile):
    return (torch.where(residual > 0, expectile, 1 - expectile) * residual.square()).mean()


@torch.no_grad()
def td_target(batch, next_value):
    target = batch["reward"].reshape(-1).clone()
    bootstrap = batch["bootstrap_mask"].reshape(-1).bool()
    if bootstrap.any():
        observation = {key: value[bootstrap] for key, value in batch["next_observation"].items()}
        target[bootstrap] += batch["discount"].reshape(-1)[bootstrap] * next_value(observation).reshape(-1)
    return target


def _metrics(batch, value, q1, q2, target, v_loss, q_loss):
    reward_means = ({f"{key}_mean": batch[key].mean().item() for key in DENSE_REWARD_FIELDS}
                    if "reward_dense" in batch else {})
    return dict(
        v_loss=v_loss.item(), q_loss=q_loss.item(), v_mean=value.mean().item(),
        q1_mean=q1.mean().item(), q2_mean=q2.mean().item(),
        td_target_mean=target.mean().item(), q_abs_diff=(q1 - q2).abs().mean().item(),
        nonzero_reward_windows=int(batch["reward"].count_nonzero()),
        terminated_windows=int(batch["terminated"].count_nonzero()),
        truncated_windows=int(batch["truncated"].count_nonzero()),
        **reward_means,
    )


class _MetricTotals:
    def __init__(self):
        self.totals = {}
        self.size = 0

    def add(self, metrics, size):
        for key, metric in metrics.items():
            self.totals[key] = self.totals.get(key, 0) + (metric if key in COUNT_METRICS else metric * size)
        self.size += size

    def result(self, phase):
        return {f"{phase}/{key}": value if key in COUNT_METRICS else value / self.size
                for key, value in self.totals.items()}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _window_metadata(dataset, horizon):
    return [sample_metadata(dataset, index, horizon) for index in range(len(dataset))]


def _prepare(config):
    train, val, stats, split = prepare_datasets(
        config.dataset, config.image_preprocess, action_horizon=config.action_horizon
    )
    source = train.dataset.source
    model_config = IQLCriticConfig(
        len(source.cameras), source.state_selection["state_dim"], source.action_selection["action_dim"],
        config.action_horizon, config.hidden_dims, config.pretrained,
        config.vision_encoder_mode, config.vision_feature_mode,
    )
    contract = {
        "action_horizon": config.action_horizon,
        "train_stride": train.dataset.stride, "val_stride": val.dataset.stride,
        "gamma": config.gamma, "camera_names": source.cameras,
        "state_selection": source.state_selection,
        "action_selection": source.action_selection,
        "reward_mode": config.reward_mode,
        "reward_definition": "discounted_sparse_terminal_success_v1",
        "labels_sha256": _sha256(config.labels_path),
        "windows_sha256": {
            name: hashlib.sha256(json.dumps(_window_metadata(dataset, config.action_horizon)).encode()).hexdigest()
            for name, dataset in (("train", train), ("val", val))
        },
        "image_preprocess": json.loads(json.dumps(asdict(config.image_preprocess))),
    }
    train_rl = RLChunkDataset(train, config.labels_path, gamma=config.gamma)
    val_rl = RLChunkDataset(val, config.labels_path, gamma=config.gamma)
    train_rl, val_rl, reward_contract = config.prepare_rewards(train_rl, val_rl)
    return train_rl, val_rl, stats, split, {**contract, **reward_contract}, model_config


def _check_reward_mode(state, mode):
    saved = state["data_contract"].get("reward_mode", "sparse")
    if saved != mode:
        raise ValueError(f"Checkpoint reward_mode={saved!r} differs from this entry point's reward_mode={mode!r}")


def _check_data(state, stats, split, contract, model_config):
    saved_contract = {
        "reward_mode": "sparse",
        "state_selection": state_selection(state["model_config"]["state_dim"]),
        "action_selection": action_selection(state["model_config"]["action_dim"]),
        **state["data_contract"],
    }
    for key, value in contract.items():
        if saved_contract.get(key) != value:
            raise ValueError(f"Dataset {key} differs from the checkpoint")
    if state["split"] != split or state["normalization_stats"] != stats:
        raise ValueError("Dataset split or normalization statistics differ from the checkpoint")
    if asdict(IQLCriticConfig(**state["model_config"])) != asdict(model_config):
        raise ValueError("Critic architecture or initialization configuration differs from the checkpoint")


def _critic_optimizer(head, encoder, learning_rate, backbone_learning_rate):
    # Keep the legacy parameter order: head, ResNet, then optional projection.
    groups = [{"params": head.parameters(), "lr": learning_rate}]
    if isinstance(encoder, SpatialVisualEncoder):
        groups.extend([{"params": encoder.backbone.parameters(), "lr": backbone_learning_rate},
                       {"params": encoder.projection.parameters(), "lr": learning_rate}])
    elif encoder is not None:
        groups.append({"params": encoder.parameters(), "lr": backbone_learning_rate})
    return torch.optim.Adam(groups, lr=learning_rate)


def _load_critic_optimizer(optimizer, state, *, legacy):
    if legacy and len(state["param_groups"]) == 1 and len(optimizer.param_groups) > 1:
        old_group = state["param_groups"][0]
        saved_ids = old_group["params"]
        if len(saved_ids) != sum(len(group["params"]) for group in optimizer.param_groups):
            raise ValueError("Legacy critic optimizer parameter count differs from the current optimizer")
        groups, offset = [], 0
        for group in optimizer.param_groups:
            end = offset + len(group["params"])
            groups.append({**old_group, "params": saved_ids[offset:end], "lr": group["lr"]})
            offset = end
        state = {**state, "param_groups": groups}
    optimizer.load_state_dict(state)


class IQLTrainer:
    def __init__(self, config, model, device):
        self.config = config
        self.model = model.to(device=device, dtype=torch.float32)
        self.device = device
        self.optimizer = None
        if self.model.config.vision_encoder_mode == "shared_trainable":
            self.optimizer = torch.optim.Adam([
                {"params": self.model.backbone.parameters(), "lr": config.backbone_learning_rate},
                {"params": self.model.q.parameters(), "lr": config.q_learning_rate},
                {"params": self.model.v.parameters(), "lr": config.v_learning_rate},
            ])
        else:
            self.v_optimizer = _critic_optimizer(self.model.v, getattr(self.model, "v_backbone", None),
                                                 config.v_learning_rate, config.backbone_learning_rate)
            self.q_optimizer = _critic_optimizer(self.model.q, getattr(self.model, "q_backbone", None),
                                                 config.q_learning_rate, config.backbone_learning_rate)
        self.global_step = self.epoch = self.batch_in_epoch = 0

    def state_dict(self):
        optimizer_state = ({"optimizer": self.optimizer.state_dict()} if self.optimizer is not None else
                           {"v_optimizer": self.v_optimizer.state_dict(), "q_optimizer": self.q_optimizer.state_dict()})
        return {
            "critic": self.model.state_dict(), **optimizer_state, "global_step": self.global_step,
            "epoch": self.epoch, "batch_in_epoch": self.batch_in_epoch, "rng_state": rng_state(),
        }

    def load_state_dict(self, state):
        for key in ("seed", "batch_size", "expectile", "target_update_rate", "v_learning_rate", "q_learning_rate"):
            if state["config"][key] != getattr(self.config, key):
                raise ValueError(f"Resume must keep the checkpoint's {key}")
        for key, default in (("vision_encoder_mode", "shared_frozen"), ("vision_feature_mode", "avg_pool_2x2")):
            if state["config"].get(key, default) != getattr(self.config, key):
                raise ValueError(f"Resume must keep the checkpoint's {key}")
        legacy_optimizer = "backbone_learning_rate" not in state["config"]
        if not legacy_optimizer and state["config"]["backbone_learning_rate"] != self.config.backbone_learning_rate:
            raise ValueError("Resume must keep the checkpoint's backbone_learning_rate")
        self.model.load_state_dict(state["critic"])
        if self.optimizer is not None:
            self.optimizer.load_state_dict(state["optimizer"])
        else:
            _load_critic_optimizer(self.v_optimizer, state["v_optimizer"], legacy=legacy_optimizer)
            _load_critic_optimizer(self.q_optimizer, state["q_optimizer"], legacy=legacy_optimizer)
        self.global_step = state["global_step"]
        self.epoch = state["epoch"]
        self.batch_in_epoch = state["batch_in_epoch"]
        restore_rng(state["rng_state"])

    def value_loss(self, observation, action, mask, *, features=None):
        with torch.no_grad():
            target_features = self.model.encode(observation, target=True)
            q1, q2 = self.model.action_values(target_features, action, mask, target=True)
        if features is None:
            features = self.model.encode(observation, branch="v")
        value = self.model.v(features)
        return value, expectile_loss(torch.minimum(q1, q2) - value, self.config.expectile)

    def q_loss(self, batch, observation, action, mask, *, features=None):
        target = td_target(batch, lambda obs: self.model.v(self.model.encode(obs, branch="v")))
        if features is None:
            features = self.model.encode(observation)
        q1, q2 = self.model.action_values(features, action, mask)
        loss = (q1 - target).square().mean() + (q2 - target).square().mean()
        return q1, q2, target, loss

    def step(self, batch):
        self.model.train()
        inputs = batch["observation"], batch["action"], batch["action_is_pad"]

        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            features = self.model.encode(batch["observation"])
            value, v_loss = self.value_loss(*inputs, features=features)
            q1, q2, target, q_loss = self.q_loss(batch, *inputs, features=features)
            (q_loss + v_loss).backward()
            self.optimizer.step()
        else:
            self.v_optimizer.zero_grad(set_to_none=True)
            value, v_loss = self.value_loss(*inputs)
            v_loss.backward()
            self.v_optimizer.step()

            self.q_optimizer.zero_grad(set_to_none=True)
            q1, q2, target, q_loss = self.q_loss(batch, *inputs)
            q_loss.backward()
            self.q_optimizer.step()

        self.model.update_target(self.config.target_update_rate)
        self.global_step += 1
        return _metrics(batch, value, q1, q2, target, v_loss, q_loss)

    @torch.no_grad()
    def validate(self, loader):
        self.model.eval()
        totals = _MetricTotals()
        for batch in loader:
            batch = move_batch(batch, self.device)
            inputs = batch["observation"], batch["action"], batch["action_is_pad"]
            features = self.model.encode(batch["observation"]) if self.optimizer is not None else None
            value, v_loss = self.value_loss(*inputs, features=features)
            q1, q2, target, q_loss = self.q_loss(batch, *inputs, features=features)
            totals.add(_metrics(batch, value, q1, q2, target, v_loss, q_loss), len(value))
        return totals.result("val")


def _train(config, directory, state):
    seed_everything(config.seed)
    train, val, stats, split, contract, model_config = _prepare(config)
    if not len(train):
        raise ValueError("The training split contains no policy windows")
    device = resolve_device(config.device)
    if state is not None:
        _check_data(state, stats, split, contract, model_config)
    model = IQLCritic(model_config if state is None else replace(model_config, pretrained=False))
    trainer = IQLTrainer(config, model, device)
    if state is not None:
        trainer.load_state_dict(state)
        if config.num_steps < trainer.global_step:
            raise ValueError("num_steps precedes the checkpoint's training step")

    directory.mkdir(parents=True, exist_ok=state is not None)
    metrics = (*MEAN_METRICS, *COUNT_METRICS)
    if config.reward_mode == "dense":
        metrics += tuple(f"{key}_mean" for key in DENSE_REWARD_FIELDS)
    columns = [f"{phase}/{key}" for phase in ("train", "val") for key in metrics]
    logger = ExperimentLogger(directory, config, resume=state is not None, extra_columns=columns)
    checkpoint_dir = directory / "checkpoints"
    best_validation = load_best_validation(checkpoint_dir, "val/loss") if state is not None else None
    metadata = {"config": asdict(config), "split": split, "normalization_stats": stats,
                "data_contract": contract, "model_config": asdict(model_config),
                "best_validation": best_validation}
    val_loader = DataLoader(val, batch_size=config.batch_size, num_workers=config.num_workers,
                            generator=torch.Generator().manual_seed(config.seed))
    totals = _MetricTotals()
    try:
        if trainer.global_step == config.num_steps:
            save_checkpoint({**metadata, **trainer.state_dict()}, checkpoint_dir,
                            step_number=trainer.global_step, keep_last_n=config.checkpoint_keep_last_n)
        while trainer.global_step < config.num_steps:
            generator = torch.Generator().manual_seed(config.seed + trainer.epoch)
            order = torch.randperm(len(train), generator=generator).tolist()
            batches = [order[i:i + config.batch_size] for i in range(0, len(order), config.batch_size)]
            start = trainer.batch_in_epoch
            remaining = config.num_steps - trainer.global_step
            loader = DataLoader(train, batch_sampler=batches[start:start + remaining], generator=generator,
                                num_workers=config.num_workers)
            for batch in loader:
                epoch = trainer.epoch
                metrics = trainer.step(move_batch(batch, device))
                totals.add(metrics, batch["action"].shape[0])
                trainer.batch_in_epoch += 1
                if trainer.batch_in_epoch == len(batches):
                    trainer.epoch += 1
                    trainer.batch_in_epoch = 0
                step = trainer.global_step
                final = step == config.num_steps
                save = final or (config.checkpoint_interval and step % config.checkpoint_interval == 0)
                log = config.logging.log_interval and step % config.logging.log_interval == 0
                if step == 1 or save or log or trainer.batch_in_epoch == 0:
                    logger.log({"epoch": epoch, "global_step": step, **totals.result("train")})
                    totals = _MetricTotals()
                if len(val) and (final or (config.validation_interval and step % config.validation_interval == 0)):
                    validation = trainer.validate(val_loader)
                    validation["val/loss"] = validation["val/q_loss"] + validation["val/v_loss"]
                    best_validation = save_best_validation(
                        checkpoint_dir, best_validation, metric="val/loss", loss=validation["val/loss"],
                        state_dict=lambda: {**metadata, **trainer.state_dict()})
                    metadata["best_validation"] = best_validation
                    logger.log({"epoch": epoch, "global_step": step, **validation,
                                "val/best_loss": best_validation["loss"], "val/best_step": best_validation["global_step"]})
                if save:
                    save_checkpoint({**metadata, **trainer.state_dict()}, checkpoint_dir,
                                    step_number=step, keep_last_n=config.checkpoint_keep_last_n)
    finally:
        logger.close()
    return checkpoint_dir / "latest_checkpoint.pt"


@torch.no_grad()
def export_advantages(checkpoint, output, device=None, *, config_type=IQLConfig, overrides=()):
    checkpoint, output = Path(checkpoint), Path(output)
    metadata_path = output.with_suffix(".metadata.json")
    if checkpoint.resolve() in (output.resolve(), metadata_path.resolve()):
        raise ValueError("Advantage export paths must differ from the checkpoint")
    checkpoint_hash = _sha256(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    _check_reward_mode(state, config_type.reward_mode)
    config = config_type.from_dict(apply_overrides(deepcopy(state["config"]), overrides))
    train, _, stats, split, contract, model_config = _prepare(config)
    _check_data(state, stats, split, contract, model_config)
    device = resolve_device(device or config.device)
    model = IQLCritic(replace(model_config, pretrained=False)).to(device).eval()
    model.load_state_dict(state["critic"])

    # Advantage only needs the current observation. Keep the wrapped policy subset's order.
    policy_train = train.policy_dataset
    windows = _window_metadata(policy_train, config.action_horizon)
    expected = {window_key(row): row["end_timestep"] for row in windows}
    if len(expected) != len(windows):
        raise ValueError("Training window keys are duplicated")
    loader = DataLoader(policy_train, batch_size=config.batch_size, num_workers=config.num_workers)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    seen = set()
    try:
        with temporary.open("w") as stream:
            for batch in tqdm(loader, desc="Exporting training advantages", disable=not config.logging.progress_bar):
                values = model.advantage(move_batch(batch, device))
                if not torch.isfinite(values).all():
                    raise FloatingPointError("Critic produced non-finite advantages")
                for episode, start, length, advantage in zip(
                    batch["episode_index"].tolist(), batch["frame_index"].tolist(),
                    batch["valid_length"].tolist(), values.tolist(), strict=True,
                ):
                    key = (episode, start, config.action_horizon)
                    end = start + length
                    if key in seen or expected.get(key) != end:
                        raise ValueError(f"Unexpected or duplicate training window {key} ending at {end}")
                    seen.add(key)
                    row = dict(trajectory_id=episode, start_timestep=start, end_timestep=end,
                               action_horizon=config.action_horizon, valid_length=length, advantage=advantage)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
        if len(seen) != len(expected):
            raise ValueError(f"Export covered {len(seen)} of {len(expected)} training windows")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    metadata = {
        "checkpoint": {"path": str(checkpoint.resolve()), "sha256": checkpoint_hash,
                       "global_step": state["global_step"]},
        "split": split, "data_contract": contract, "reward_labels_path": config.labels_path,
        "vision_encoder_mode": config.vision_encoder_mode,
        "vision_feature_mode": config.vision_feature_mode,
        "record_count": len(seen), "advantage_definition": "min(target_q1, target_q2) - v",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main(argv=None, *, config_type=IQLConfig, default_config="configs/iql_critic.json"):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--config", type=Path)
    train.add_argument("--set", dest="overrides", action="append", default=[])
    train.add_argument("--resume", type=Path)
    train.add_argument("--run-dir", type=Path)
    export = commands.add_parser("export")
    export.add_argument("--checkpoint", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--device")
    export.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    if args.command == "export":
        metadata = export_advantages(args.checkpoint, args.output, args.device,
                                     config_type=config_type, overrides=args.overrides)
        print(f"Exported {metadata['record_count']} windows to {args.output}")
        return
    state = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if state is not None:
        _check_reward_mode(state, config_type.reward_mode)
    config_path = args.config or Path(default_config)
    values = deepcopy(state["config"]) if state is not None and args.config is None else json.loads(config_path.read_text())
    config = config_type.from_dict(apply_overrides(values, args.overrides))
    if args.run_dir:
        directory = args.run_dir
    elif args.resume:
        directory = args.resume.resolve().parent.parent
    else:
        name = "iql-dense-critic" if config.reward_mode == "dense" else "iql-critic"
        directory = Path(config.output_root) / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    print(f"Critic checkpoint: {_train(config, directory, state)}")


if __name__ == "__main__":
    main()
