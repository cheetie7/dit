"""Select progress-shaped rewards for the shared IQL train and export commands."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import ClassVar

from awbc_data.iql_dense import (
    DEFAULT_PROGRESS_REWARD_CLIP, DEFAULT_SHAPING_SCALE, PROGRESS_REWARD_MODES, DenseRLChunkDataset, load_progress,
)
from . import iql


@dataclass(kw_only=True)
class IQLDenseConfig(iql.IQLConfig):
    reward_mode: ClassVar[str] = "dense"
    progress_path: str
    shaping_scale: float = DEFAULT_SHAPING_SCALE
    progress_reward_clip: float = DEFAULT_PROGRESS_REWARD_CLIP
    progress_reward_mode: str = "difference"

    def __post_init__(self):
        super().__post_init__()
        self.progress_path = str(Path(self.progress_path).resolve())
        if not math.isfinite(self.shaping_scale):
            raise ValueError("shaping_scale must be finite")
        if self.progress_reward_mode not in PROGRESS_REWARD_MODES:
            raise ValueError(f"progress_reward_mode must be one of {PROGRESS_REWARD_MODES}")
        if self.progress_reward_mode == "difference":
            clip = self.progress_reward_clip
            if type(clip) not in (int, float) or not math.isfinite(clip) or clip <= 0:
                raise ValueError("progress_reward_clip must be finite and positive")

    def prepare_rewards(self, train, val):
        potentials, fingerprint = load_progress(self.progress_path, train.chunks.source)
        difference = self.progress_reward_mode == "difference"
        contract = {
            "reward_definition": ("discounted_sparse_terminal_success_plus_clipped_progress_difference_v3" if difference
                                  else "discounted_sparse_terminal_success_plus_end_progress_v4"),
            "progress_labels_sha256": fingerprint,
            "progress_interpolation": "linear_between_raw_labeled_frames",
            "shaping_scale": self.shaping_scale,
        }
        if difference:
            contract["progress_reward_clip"] = self.progress_reward_clip
        settings = {"shaping_scale": self.shaping_scale, "progress_reward_clip": self.progress_reward_clip,
                    "progress_reward_mode": self.progress_reward_mode}
        return (DenseRLChunkDataset(train, potentials, **settings),
                DenseRLChunkDataset(val, potentials, **settings), contract)


def main(argv=None):
    return iql.main(argv, config_type=IQLDenseConfig, default_config="configs/iql_dense_critic.json")


if __name__ == "__main__":
    main()
