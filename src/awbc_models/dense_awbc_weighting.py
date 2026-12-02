"""Fuse static critic scores and RoboMeter progress at a policy optimizer update."""

import math

import torch
from torch import nn


class DenseAWBCWeighting(nn.Module):
    min_weight = None

    def __init__(self, advantages, progress_deltas, config):
        super().__init__()
        if not math.isfinite(config.critic_weight_cap) or config.critic_weight_cap <= 0:
            raise ValueError("critic_weight_cap must be finite and positive")
        threshold = config.robometer_threshold
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("robometer_threshold must be finite and nonnegative")
        normalization_scale = config.robometer_normalization_scale
        if normalization_scale is None:
            if threshold == 0:
                raise ValueError("robometer_threshold=0 requires robometer_normalization_scale")
            normalization_scale = threshold
        if not math.isfinite(normalization_scale) or normalization_scale <= 0:
            raise ValueError("robometer_normalization_scale must be finite and positive")
        if not math.isfinite(config.beta_q) or not math.isfinite(config.robometer_scale_start):
            raise ValueError("beta_q and robometer_scale_start must be finite")
        if config.robometer_decay_enabled and not config.robometer_decay_steps > 0:
            raise ValueError("robometer_decay_steps must be positive when decay is enabled")
        for name in ("min_weight", "max_weight"):
            bound = getattr(config, name)
            if bound is not None and (not math.isfinite(bound) or bound <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if config.min_weight is not None and config.max_weight is not None and config.min_weight > config.max_weight:
            raise ValueError("min_weight must not exceed max_weight")
        self.config = config
        # Keep these static vectors on CPU in float64, including on MPS runs.
        log_q = config.beta_q * torch.as_tensor(advantages, dtype=torch.float64, device="cpu").detach()
        cap = math.log(config.critic_weight_cap)
        self.log_q = log_q.clamp_max(cap)
        self.critic_clipped = log_q > cap
        delta = torch.as_tensor(progress_deltas, dtype=torch.float64, device="cpu").detach()
        self.above_threshold = delta.abs() > threshold
        normalized_excess = delta.abs() / normalization_scale - threshold / normalization_scale
        self.progress_gate = delta.sign() * normalized_excess.clamp_min(0)

    def robometer_scale(self, step):
        scale = self.config.robometer_scale_start
        if self.config.robometer_decay_enabled:
            scale *= max(1 - step / self.config.robometer_decay_steps, 0)
        return scale

    def normalized_weights(self, indices, scale):
        log_weights = self.log_q[indices]
        if scale != 0:
            log_weights = log_weights + scale * self.progress_gate[indices]
        # Clip raw fused weights in log space, before update-wide normalization.
        if self.config.min_weight is not None:
            log_weights = log_weights.clamp_min(math.log(self.config.min_weight))
        if self.config.max_weight is not None:
            log_weights = log_weights.clamp_max(math.log(self.config.max_weight))
        weights = torch.softmax(log_weights, dim=0)
        if not torch.isfinite(weights).all():
            raise FloatingPointError("Nonfinite fused weights; review critic scores, progress threshold and scale")
        return weights
