from dataclasses import asdict
import math
from time import perf_counter

import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from awbc_models.euler import synchronize
from awbc_models.dense_awbc_weighting import DenseAWBCWeighting
from .checkpoint import load_best_validation, save_best_validation, save_checkpoint
from .config import IQL_OBJECTIVES, WEIGHTED_OBJECTIVES
from .criticality_sampling import CriticalitySampling, SAMPLING_METRICS
from .ema import EMA
from .logging import ExperimentLogger
from .optim import build_optimizer, build_scheduler, optimizer_summary
from .runtime import Precision, move_batch, restore_rng, rng_state
from .advantage import training_forward
from .advantage_analysis import DENSE_WEIGHT_METRICS, summarize_rows, write_analysis
from .sim_validation import SIM_METRICS, evaluate_snapshot


class Trainer:
    def __init__(self, config, policy, train_dataset, val_dataset, stats, manifest, directory, device,
                 resume_state=None, weighting=None):
        self.config, self.policy = config, policy.to(device)
        self.train_dataset, self.val_dataset = train_dataset, val_dataset
        self.stats, self.manifest, self.directory, self.device = stats, manifest, directory, device
        self.optimizer = build_optimizer(self.policy, config.optimizer)
        self.num_batches = math.ceil(len(train_dataset)/config.training.batch_size)
        self.updates_per_epoch = math.ceil(self.num_batches/config.training.gradient_accumulation_steps)
        self.total_steps = (config.training.num_steps if config.training.num_steps is not None
                            else self.updates_per_epoch*config.training.num_epochs)
        if self.total_steps <= 0:
            raise ValueError("The training update budget must be positive")
        # Resuming with a larger stopping budget keeps the checkpoint's LR schedule.
        self.scheduler_total_steps = self.total_steps
        if resume_state is not None:
            self.scheduler_total_steps = resume_state.get("scheduler_total_steps", resume_state["total_steps"])
        self.scheduler = build_scheduler(self.optimizer, config.scheduler, self.scheduler_total_steps)
        self.precision = Precision(config.amp, device)
        self.ema = EMA(self.policy, config.ema.decay) if config.ema.enabled else None
        self.epoch = self.batch_in_epoch = self.global_step = 0
        self.epoch_loss_sum = self.epoch_samples = self.epoch_seconds = 0
        self.fixed_pair = None
        self.last_update_metrics = {}
        self.last_validation_step = -1
        self.last_validation = {}
        self.last_sim_eval_step = -1
        self.last_sim_eval = {}
        self.best_validation = None
        self.validation_metric = "val/ema_loss" if self.ema is not None and config.validation.use_ema else "val/loss"
        self.checkpoint_dir = directory / "checkpoints"
        objective = config.training.objective
        if objective not in ("fm", *WEIGHTED_OBJECTIVES):
            raise ValueError(f"training.objective must be one of {('fm', *WEIGHTED_OBJECTIVES)}")
        weighted = objective in WEIGHTED_OBJECTIVES
        self.weighting = weighting.to(device) if weighting is not None and weighted else None
        if weighted and self.weighting is None:
            raise ValueError(f"{objective} requires aligned labels and an AdvantageWeighting module")
        self.dense_weighting = self.weighting if isinstance(self.weighting, DenseAWBCWeighting) else None
        if self.dense_weighting:
            indices = torch.arange(len(train_dataset))
            while isinstance(train_dataset, Subset):
                indices = torch.as_tensor(train_dataset.indices, dtype=torch.long)[indices]
                train_dataset = train_dataset.dataset
            self.dense_indices = indices
        self.epoch_awr_rows = []
        self.epoch_weighted_sum = self.epoch_weight_sum = 0.
        sampling = config.criticality_sampling
        self.sampling = CriticalitySampling(sampling, self.train_dataset, manifest) if sampling.enabled else None
        if resume_state is not None:
            self.load_state(resume_state)
            self.best_validation = load_best_validation(self.checkpoint_dir, self.validation_metric)
        sampling_columns = SAMPLING_METRICS if self.sampling else ()
        self.logger = ExperimentLogger(directory, config, resume=resume_state is not None,
                                       extra_columns=(*DENSE_WEIGHT_METRICS, *SIM_METRICS, *sampling_columns))
        if self.sampling:
            self.sampling.log_summary(self.logger.logger)
        self.summary = optimizer_summary(self.policy, self.optimizer)
        self.logger.logger.info("Parameters and optimizer: %s", self.summary)
        self.logger.logger.info("Device=%s AMP=%s scaler=%s planned updates=%s", device,
                                config.amp.dtype if self.precision.enabled else "float32",
                                self.precision.scaler.is_enabled(), self.total_steps)
        for name, steps, epochs in (("Validation", config.validation.update_interval, config.validation.interval),
                                    ("Periodic checkpoint", config.checkpoint.update_interval, config.checkpoint.save_interval)):
            frequency = f"every {steps} optimizer updates" if steps else f"every {epochs} epochs" if epochs else "disabled"
            self.logger.logger.info("%s schedule: %s", name, frequency)

    def epoch_batches(self):
        if self.config.training.overfit_one_batch:
            order = list(range(len(self.train_dataset)))
        else:
            generator = torch.Generator().manual_seed(self.config.training.seed + self.epoch)
            if self.sampling:
                order = torch.multinomial(self.sampling.weights, num_samples=len(self.train_dataset),
                                          replacement=True, generator=generator).tolist()
            else:
                order = torch.randperm(len(self.train_dataset), generator=generator).tolist()
        size = self.config.training.batch_size
        return [order[i:i+size] for i in range(0, len(order), size)]

    def loader(self, dataset, *, batches=None, validation=False):
        kwargs = dict(num_workers=self.config.training.num_workers, pin_memory=self.device.type == "cuda",
                      generator=torch.Generator().manual_seed(self.config.training.seed+self.epoch))
        if batches is not None:
            return DataLoader(dataset, batch_sampler=batches, **kwargs)
        return DataLoader(dataset, batch_size=self.config.validation.batch_size, shuffle=False, **kwargs)

    def training_pair(self, batch, generator):
        action = batch["action"]
        shape = (action.shape[0], self.policy.config.dit.action_horizon, self.policy.config.dit.action_dim)
        return {"noise": torch.randn(shape, generator=generator, dtype=action.dtype).to(self.device),
                "timestep": torch.rand(shape[0], generator=generator).to(self.device)}

    @torch.inference_mode()
    def validate(self):
        policies = {"val/loss": self.policy}
        if self.ema is not None and self.config.validation.use_ema:
            policies["val/ema_loss"] = self.ema.policy
        for policy in policies.values():
            policy.eval()
        sums = {name: 0. for name in policies}
        count = 0
        generator = torch.Generator().manual_seed(self.config.validation.seed)
        loader = self.loader(self.val_dataset, validation=True)
        for batch in tqdm(loader, desc=f"Validation at step {self.global_step}", unit="batch", leave=False,
                          dynamic_ncols=True, disable=not self.config.logging.progress_bar):
            batch = move_batch(batch, self.device)
            pair = self.training_pair(batch, generator)
            for name, policy in policies.items():
                with self.precision.autocast():
                    output = policy(batch, **pair)
                lengths = output["valid_action_count"]
                sums[name] += (output["per_sample_loss"].float() * lengths).sum().item()
            count += lengths.sum().item()
        result = {name: total/count for name, total in sums.items()}
        if not all(math.isfinite(value) for value in result.values()):
            raise FloatingPointError("Validation produced NaN or Inf")
        return result

    def state_dict(self):
        return {"sampling_fingerprint": self.sampling.fingerprint if self.sampling else None,
                "epoch": self.epoch, "batch_in_epoch": self.batch_in_epoch, "global_step": self.global_step,
                "policy": self.policy.state_dict(), "ema": self.ema.state_dict() if self.ema else None,
                "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                "grad_scaler": self.precision.scaler.state_dict(), "config": asdict(self.config),
                "normalization_stats": self.stats, "split": self.manifest,
                "policy_config": asdict(self.policy.config), "rng_state": rng_state(),
                "epoch_loss_sum": self.epoch_loss_sum, "epoch_samples": self.epoch_samples,
                "epoch_seconds": self.epoch_seconds, "fixed_pair": self.fixed_pair,
                "total_steps": self.total_steps, "scheduler_total_steps": self.scheduler_total_steps,
                "last_update_metrics": self.last_update_metrics,
                "advantage_weighting": self.weighting.state_dict() if self.weighting else None,
                "epoch_awr_rows": self.epoch_awr_rows, "epoch_weighted_sum": self.epoch_weighted_sum,
                "epoch_weight_sum": self.epoch_weight_sum,
                "last_validation_step": self.last_validation_step, "last_validation": self.last_validation,
                "last_sim_eval_step": self.last_sim_eval_step, "last_sim_eval": self.last_sim_eval,
                "best_validation": self.best_validation}

    def load_state(self, state):
        saved = state["config"].get("criticality_sampling", {})
        if saved.get("enabled", False) != self.config.criticality_sampling.enabled:
            raise ValueError("Resume cannot change criticality sampling mode")
        if self.sampling and (saved != asdict(self.config.criticality_sampling)
                              or state.get("sampling_fingerprint") != self.sampling.fingerprint):
            raise ValueError("Resume criticality sampling configuration, labels or order changed")
        original = state["config"]["training"]
        objective = self.config.training.objective
        if original.get("objective", "fm") != objective:
            raise ValueError("Resume cannot change the training objective; start a separate comparison run")
        if objective in IQL_OBJECTIVES:
            for key, description in (("iql_critic_checkpoint", "critic checkpoint"),
                                     ("advantage_fingerprint", "label fingerprint"),
                                     ("iql_advantage_statistics", "normalization statistics")):
                if state["split"][key] != self.manifest[key]:
                    raise ValueError(f"Resume IQL Advantage {description} differs from the checkpoint")
        if objective == "iql_dense_awbc":
            if state["split"]["robometer_progress_sha256"] != self.manifest["robometer_progress_sha256"]:
                raise ValueError("Resume RoboMeter progress fingerprint differs from the checkpoint")
            original_dense_awbc = {"robometer_normalization_scale": None, "min_weight": None, "max_weight": None,
                                   **state["config"]["dense_awbc"]}

            if original_dense_awbc != asdict(self.config.dense_awbc):
                raise ValueError("Resume must retain the original Dense AWBC weight configuration")
        if state["normalization_stats"] != self.stats or state["split"] != self.manifest:
            raise ValueError("Resume dataset split/statistics differ from the checkpoint")
        if self.total_steps != state["total_steps"] and (
            self.config.training.num_steps is None or self.total_steps < state["total_steps"]
        ):
            raise ValueError("Resume must retain the update budget or extend it with training.num_steps")
        original_weighting = {"advantage_field": "advantage", **state["config"].get("advantage_weighting", {})}
        if original_weighting != asdict(self.config.advantage_weighting) and self.weighting:
            raise ValueError("Resume must retain the original advantage normalization/weighting configuration")
        if any(original[key] != getattr(self.config.training, key)
               for key in ("seed", "batch_size", "gradient_accumulation_steps")):
            raise ValueError("Resume must retain seed, batch_size and gradient_accumulation_steps to preserve the data cursor")
        self.policy.load_state_dict(state["policy"])
        if self.ema is not None:
            self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.precision.scaler.load_state_dict(state["grad_scaler"])
        if self.weighting is not None:
            self.weighting.load_state_dict(state["advantage_weighting"])
        self.epoch_awr_rows = state.get("epoch_awr_rows", [])
        self.epoch_weighted_sum = state.get("epoch_weighted_sum", 0.)
        self.epoch_weight_sum = state.get("epoch_weight_sum", 0.)
        self.last_validation_step = state.get("last_validation_step", -1)
        self.last_validation = state.get("last_validation", {})
        self.last_sim_eval_step = state.get("last_sim_eval_step", -1)
        self.last_sim_eval = state.get("last_sim_eval", {})
        for name in ("epoch", "batch_in_epoch", "global_step", "epoch_loss_sum", "epoch_samples", "epoch_seconds", "fixed_pair", "last_update_metrics"):
            setattr(self, name, state[name])
        restore_rng(state["rng_state"])

    def save(self, periodic=False, *, step_periodic=False):
        config = self.config.checkpoint
        save_checkpoint(self.state_dict(), self.checkpoint_dir,
                        epoch_number=self.epoch if periodic else None, keep_last_n=config.keep_last_n,
                        step_number=self.global_step if step_periodic else None)

    def _validate_and_log(self):
        self.last_validation = self.validate()
        self.last_validation_step = self.global_step
        self.policy.train()
        weights = "ema" if self.validation_metric == "val/ema_loss" else "raw"
        self.best_validation = save_best_validation(
            self.checkpoint_dir, self.best_validation, metric=self.validation_metric,
            loss=self.last_validation[self.validation_metric], state_dict=self.state_dict, weights=weights)
        self.logger.log({"epoch": self.epoch, "global_step": self.global_step, **self.last_validation,
                         "val/best_loss": self.best_validation["loss"],
                         "val/best_step": self.best_validation["global_step"]})

    def _sim_evaluate_and_log(self):
        self.last_sim_eval = evaluate_snapshot(self)
        self.last_sim_eval_step = self.global_step
        self.logger.log({"epoch": self.epoch, "global_step": self.global_step, **self.last_sim_eval})

    def fit(self):
        with logging_redirect_tqdm(loggers=[self.logger.logger]), tqdm(
                total=self.total_steps, initial=self.global_step, desc="Training", unit="update",
                dynamic_ncols=True, disable=not self.config.logging.progress_bar) as progress:
            return self._fit(progress)

    def _fit(self, progress):
        config = self.config.training
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        parameters = [p for p in self.policy.parameters() if p.requires_grad]
        has_validation = len(self.val_dataset) > 0
        while (self.global_step < self.total_steps if config.num_steps is not None else self.epoch < config.num_epochs):
            if config.max_updates is not None and self.global_step >= config.max_updates:
                break
            self.policy.train()
            batches = self.epoch_batches()
            start_batch = self.batch_in_epoch
            loader = self.loader(self.train_dataset, batches=batches[start_batch:])
            end = perf_counter()
            window_loss = window_samples = window_data_time = window_batch_time = 0
            window_weighted_sum = window_weight_sum = 0.
            window_awr_rows = []
            step_checkpoint_due = False
            step_validation_due = False
            sim_eval_due = False
            for index, batch in enumerate(loader, start=start_batch):
                data_time = perf_counter()-end
                start = perf_counter()
                batch = move_batch(batch, self.device)
                window_start = index//config.gradient_accumulation_steps*config.gradient_accumulation_steps
                window_end = min(window_start+config.gradient_accumulation_steps, len(batches))
                window_count = sum(len(indices) for indices in batches[window_start:window_end])
                if self.dense_weighting and index == window_start:
                    indices = [item for batch_indices in batches[window_start:window_end] for item in batch_indices]
                    dense_indices = self.dense_indices[indices]
                    robometer_scale = self.dense_weighting.robometer_scale(self.global_step)
                    dense_weights = self.dense_weighting.normalized_weights(dense_indices, robometer_scale)
                pair = {}
                if config.overfit_one_batch:
                    if self.fixed_pair is None:
                        self.fixed_pair = self.training_pair(batch, torch.Generator().manual_seed(config.seed+9999))
                    pair = self.fixed_pair
                with self.precision.autocast():
                    output = training_forward(self.policy, batch, None if self.dense_weighting else self.weighting, **pair)
                    loss = output["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss at update {self.global_step}")
                count = batch["action"].shape[0]
                lengths = output["valid_action_count"]
                per_sample = output["per_sample_loss"]
                sample_weights = output["sample_weight"]
                if self.weighting:
                    if self.dense_weighting:
                        offset = (index - window_start) * config.batch_size
                        selection = slice(offset, offset + count)
                        sample_weights = dense_weights[selection].to(per_sample)
                        sources = dense_indices[selection]
                        clipped = self.dense_weighting.critic_clipped[sources].tolist()
                    else:
                        clipped = self.weighting.clip_flags(batch["advantage"]).tolist()
                    rows = [{"trajectory_id": int(e), "advantage": float(a), "weight": float(w), "loss": float(l), "clipped": bool(c)}
                            for e, a, w, l, c in zip(batch["trajectory_id"].tolist(), batch["advantage"].tolist(),
                                                   sample_weights.tolist(), output["per_sample_loss"].detach().tolist(), clipped)]
                    if self.dense_weighting:
                        for row, above in zip(rows, self.dense_weighting.above_threshold[sources].tolist()):
                            row["above_threshold"] = above
                    self.epoch_awr_rows.extend(rows)
                    window_awr_rows.extend(rows)
                # Accumulate weighted token sums. The exact denominator is only known
                # after the final microbatch, so keep AMP gradients near mean-loss scale.
                mass = sample_weights * lengths
                weight_mass = mass.sum().item()
                numerator = (mass * per_sample).sum()
                weighted_sum = numerator.detach().item()
                nominal_mass = self.policy.config.dit.action_horizon * (1 if self.dense_weighting else window_count)
                if window_end == window_start + 1:
                    scaled_loss = numerator / weight_mass if self.dense_weighting else loss
                else:
                    scaled_loss = numerator / nominal_mass
                self.precision.scaler.scale(scaled_loss).backward()
                loss_sum = (per_sample.detach() * lengths).sum().item()
                action_count = lengths.sum().item()
                window_loss += loss_sum
                window_weighted_sum += weighted_sum
                window_weight_sum += weight_mass
                self.epoch_weighted_sum += weighted_sum
                self.epoch_weight_sum += weight_mass
                window_samples += action_count
                self.epoch_loss_sum += loss_sum
                self.epoch_samples += action_count
                self.batch_in_epoch = index+1
                if index+1 == window_end:
                    scaler = self.precision.scaler
                    if window_end > window_start + 1:
                        # Normalize before AMP checks and gradient clipping.
                        correction = nominal_mass / window_weight_sum
                        for parameter in parameters:
                            if parameter.grad is not None:
                                parameter.grad.mul_(correction)
                    scaler.unscale_(self.optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(parameters, config.gradient_clip_norm)
                    if not scaler.is_enabled() and not torch.isfinite(norm):
                        raise FloatingPointError("Nonfinite gradient norm")
                    previous_scale = scaler.get_scale()
                    learning_rates = {group["name"]: group["lr"] for group in self.optimizer.param_groups}
                    scaler.step(self.optimizer)
                    scaler.update()
                    updated = scaler.get_scale() >= previous_scale
                    if updated:
                        self.global_step += 1
                        self.scheduler.step()
                        if self.ema is not None:
                            self.ema.update(self.policy)
                    self.optimizer.zero_grad(set_to_none=True)
                synchronize(self.device)
                batch_time = perf_counter()-start
                self.epoch_seconds += batch_time+data_time
                window_data_time += data_time
                window_batch_time += batch_time
                if index+1 == window_end:
                    metrics = {"epoch": self.epoch, "global_step": self.global_step,
                               "train/loss": window_weighted_sum/window_weight_sum if self.weighting else window_loss/window_samples,
                               "train/gradient_norm": norm.item() if torch.isfinite(norm) else None,
                               "train/learning_rate": max(learning_rates.values()), "train/group_lrs": learning_rates,
                               "train/skipped_update": int(not updated),
                               "system/data_time": window_data_time, "system/step_time": window_batch_time,
                               "system/gpu_memory": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0}
                    if self.weighting:
                        metrics.update({"train/unweighted_loss": window_loss/window_samples,
                                        "train/weighted_loss": window_weighted_sum/window_weight_sum,
                                        **summarize_rows(window_awr_rows, self.weighting.min_weight)})
                    if self.dense_weighting:
                        metrics["robometer/scale"] = robometer_scale
                    if self.global_step % self.config.logging.log_interval == 0 or not updated:
                        self.logger.log(metrics)
                    self.last_update_metrics = metrics
                    progress.set_postfix(epoch=self.epoch+1, loss=f"{metrics['train/loss']:.4f}",
                                         lr=f"{metrics['train/learning_rate']:.2e}", refresh=False)
                    if updated:
                        progress.update(1)
                    window_loss = window_samples = window_data_time = window_batch_time = 0
                    window_weighted_sum = window_weight_sum = 0.
                    window_awr_rows = []
                    validation_interval = self.config.validation.update_interval
                    step_validation_due = (has_validation and updated and validation_interval
                                           and self.global_step % validation_interval == 0)
                    if step_validation_due and index+1 < len(batches):
                        self._validate_and_log()
                    sim = self.config.sim_eval
                    sim_eval_due = (updated and sim.enabled and self.global_step >= sim.start_step
                                    and (self.global_step - sim.start_step) % sim.update_interval == 0)
                    if sim_eval_due and index+1 < len(batches) and self.last_sim_eval_step != self.global_step:
                        self._sim_evaluate_and_log()
                    stop_requested = ((config.max_updates is not None and self.global_step >= config.max_updates)
                                      or (config.num_steps is not None and self.global_step >= self.total_steps))
                    checkpoint_interval = self.config.checkpoint.update_interval
                    step_checkpoint_due = bool(updated and checkpoint_interval and self.global_step % checkpoint_interval == 0)
                    # At epoch boundaries or stopping points, save after advancing the data cursor below.
                    if step_checkpoint_due and not stop_requested and index+1 < len(batches):
                        self.save(step_periodic=True)
                    if stop_requested:
                        break
                end = perf_counter()
            completed = self.batch_in_epoch == len(batches)
            epoch_metrics = {**self.last_update_metrics, "epoch": self.epoch, "global_step": self.global_step,
                             "train/loss": self.epoch_loss_sum/self.epoch_samples,
                             "system/epoch_time": self.epoch_seconds}
            if self.weighting:
                epoch_metrics.update({"train/loss": self.epoch_weighted_sum/self.epoch_weight_sum,
                                      "train/weighted_loss": self.epoch_weighted_sum/self.epoch_weight_sum,
                                      "train/unweighted_loss": self.epoch_loss_sum/self.epoch_samples,
                                      **summarize_rows(self.epoch_awr_rows, self.weighting.min_weight)})
                write_analysis(self.epoch_awr_rows, self.directory / "advantage_analysis" / f"epoch_{self.epoch:04d}_step_{self.global_step}",
                               self.weighting.min_weight)
            stopping = ((config.max_updates is not None and self.global_step >= config.max_updates)
                        or (config.num_steps is not None and self.global_step >= self.total_steps))
            finished = stopping or (completed and config.num_steps is None and self.epoch+1 >= config.num_epochs)
            validation = self.config.validation
            epoch_validation_due = (not validation.update_interval and validation.interval and completed
                                    and (self.epoch+1) % validation.interval == 0)
            final_validation_due = finished and (validation.update_interval or validation.interval)
            if self.sampling:
                epoch_metrics.update(self.sampling.metrics(batches, self.batch_in_epoch))
            if completed:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.epoch_loss_sum = self.epoch_samples = self.epoch_seconds = 0
                self.epoch_awr_rows = []
                self.epoch_weighted_sum = self.epoch_weight_sum = 0.
            if (has_validation and (step_validation_due or epoch_validation_due or final_validation_due)
                    and self.last_validation_step != self.global_step):
                self._validate_and_log()
            if self.last_validation_step == self.global_step:
                epoch_metrics.update(self.last_validation)
            self.logger.log(epoch_metrics)
            sim = self.config.sim_eval
            if (sim.enabled and self.global_step >= sim.start_step and self.last_sim_eval_step != self.global_step
                    and (sim_eval_due or finished)):
                self._sim_evaluate_and_log()
            checkpoint = self.config.checkpoint
            periodic = (not checkpoint.update_interval and completed and checkpoint.save_interval
                        and self.epoch % checkpoint.save_interval == 0)
            if not checkpoint.update_interval or step_checkpoint_due or finished:
                self.save(periodic=periodic, step_periodic=step_checkpoint_due)
        return {"global_step": self.global_step, "epoch": self.epoch, "batch_in_epoch": self.batch_in_epoch,
                "validation": self.last_validation, "ema_updates": self.ema.num_updates if self.ema else 0,
                "best_validation": self.best_validation}
