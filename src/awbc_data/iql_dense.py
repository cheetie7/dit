"""Interpolate raw RoboMeter progress and shape existing IQL window rewards."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from .dataset import action_windows


DEFAULT_SHAPING_SCALE = 0.2
DEFAULT_PROGRESS_REWARD_CLIP = 0.25
PROGRESS_REWARD_MODES = ("difference", "end_progress")


def load_progress(path, source, *, episode_ids=None, allow_partial=False):
    """Return per-episode frame potentials and the fingerprint of the input JSONL."""
    content = Path(path).read_bytes()
    points = {episode: {} for episode in (source.rows if episode_ids is None else episode_ids)}
    for line in content.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        episode = row["episode_index"]
        if type(episode) is not int or episode not in source.rows:
            raise ValueError(f"Unknown progress episode_index {episode!r}")
        if episode not in points:
            continue
        frame = row["relative_frame_index"]  # LeRobot's episode-local frame_index.
        progress = row["progress_raw"]
        last = len(source.rows[episode]["frame_index"]) - 1
        if type(frame) is not int or not 0 <= frame <= last:
            raise ValueError(f"Progress episode {episode}, frame {frame!r} is outside [0, {last}]")
        if frame in points[episode]:
            raise ValueError(f"Duplicate progress for episode {episode}, frame {frame}")
        if not math.isfinite(progress):
            raise ValueError(f"Nonfinite progress for episode {episode}, frame {frame}")
        points[episode][frame] = progress

    potentials = {}
    for episode, labels in points.items():
        last = len(source.rows[episode]["frame_index"]) - 1
        missing = [frame for frame in (0, last) if frame not in labels]
        if missing and not allow_partial:
            raise ValueError(f"Missing progress for episode {episode}, boundary frames {missing}")
        if labels:
            frames, scores = zip(*sorted(labels.items()))
            potentials[episode] = np.interp(np.arange(last + 1), frames, scores, left=np.nan, right=np.nan)
        else:
            potentials[episode] = np.full(last + 1, np.nan)
    return potentials, hashlib.sha256(content).hexdigest()


def progress_windows(progress, action_horizon):
    """Stride-one action windows with progress at both actual observation boundaries."""
    windows = np.asarray(list(action_windows(len(progress) - 1, action_horizon, stride=1)))
    starts, lengths = windows.T
    before, after = progress[starts], progress[starts + lengths]
    valid = np.isfinite(before) & np.isfinite(after)
    return starts[valid], lengths[valid], after[valid] - before[valid]


class DenseRLChunkDataset(Dataset):
    def __init__(self, base, potentials, *, shaping_scale=DEFAULT_SHAPING_SCALE,
                 progress_reward_clip=DEFAULT_PROGRESS_REWARD_CLIP, progress_reward_mode="difference"):
        if progress_reward_mode not in PROGRESS_REWARD_MODES:
            raise ValueError(f"progress_reward_mode must be one of {PROGRESS_REWARD_MODES}")
        self.base = base
        self.policy_dataset = base.policy_dataset
        self.potentials = potentials
        self.shaping_scale = shaping_scale
        self.progress_reward_clip = progress_reward_clip
        self.progress_reward_mode = progress_reward_mode

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        sample = self.base[index]
        progress = self.potentials[sample["episode_index"].item()]
        sparse = sample["reward"]
        end = sparse.new_tensor(progress[sample["next_frame_index"].item()])
        dense = end
        if self.progress_reward_mode == "difference":
            start = sparse.new_tensor(progress[sample["frame_index"].item()])
            dense = (end - start).clamp(-self.progress_reward_clip, self.progress_reward_clip)
        reward = sparse if self.shaping_scale == 0 else sparse + self.shaping_scale * dense
        return {**sample, "reward_sparse": sparse, "reward_dense": dense, "reward": reward}
