"""Optional LeRobot v3 writer for synchronous policy rollouts."""

import math
from pathlib import Path

import numpy as np

from .sim_mapping import ACTION_NAMES, STATE_FIELDS, STATE_NAMES


class LeRobotRecording:
    """Stream one dataset's RGB/state rows; discard unfinished episode buffers."""

    def __init__(self, root, mapping, fps):
        if not math.isclose(fps, round(fps), abs_tol=1e-6):
            raise ValueError("LeRobot export requires an integer action FPS")
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as error:
            raise ImportError("--save-lerobot requires lerobot==0.4.4 in the evaluation Python environment") from error
        self.mapping = mapping
        self.features = {
            'observation.state': {'dtype': 'float32', 'shape': (44,), 'names': STATE_NAMES},
            'action': {'dtype': 'float32', 'shape': (16,), 'names': ACTION_NAMES},
            'next.reward': {'dtype': 'float32', 'shape': (1,), 'names': None},
            'next.done': {'dtype': 'bool', 'shape': (1,), 'names': None},
            'annotation.action_valid': {'dtype': 'bool', 'shape': (1,), 'names': None},
        }
        for camera in mapping.cameras:
            self.features[camera] = {'dtype': 'video', 'shape': (mapping.height, mapping.width, 3),
                                     'names': ['height', 'width', 'channels']}
        self.dataset = LeRobotDataset.create(
            repo_id='local/policy_rollouts', root=Path(root), fps=round(fps), features=self.features,
            robot_type='simulation_simple_mobile_bimanual_xarm7_robotiq', use_videos=bool(mapping.cameras),
            image_writer_threads=4 if mapping.cameras else 0, image_writer_processes=0,
            batch_encoding_size=1, encoder_threads=1,
        )
        self.count = 0

    def observe(self, env, observation):
        """Copy full measured state [44] and synchronized mapped uint8 RGB images."""
        state = []
        for field, (shape, _) in STATE_FIELDS.items():
            value = np.asarray(observation[field], dtype=np.float32)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f'Invalid export state {field}: expected finite {shape}')
            state.append(value.reshape(-1))
        frame = {'observation.state': np.concatenate(state)}
        if self.mapping.cameras:
            images = env.sampled_camera_observations(width=self.mapping.width, height=self.mapping.height,
                                                     include_depth=False, force=True)
            for camera, key in self.mapping.cameras.items():
                image = np.asarray(images[key])
                if image.dtype != np.uint8 or image.shape != (self.mapping.height, self.mapping.width, 3):
                    raise ValueError(f'Invalid export RGB frame {key}')
                frame[camera] = image.copy()
        return frame

    def add(self, frame, action, reward=0., done=False, valid=True):
        """Pair pre-action observation with the applied full [16] control command."""
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (16,) or not np.isfinite(action).all() or not math.isfinite(reward):
            raise ValueError('Export requires finite actions [16] and reward')
        self.dataset.add_frame({**frame, 'action': action.copy(),
                                'next.reward': np.asarray([reward], dtype=np.float32),
                                'next.done': np.asarray([done], dtype=bool),
                                'annotation.action_valid': np.asarray([valid], dtype=bool),
                                'task': 'Pick up the two-tone block and insert it into the socket.'})

    def finish(self, env, observation):
        """Keep final observation with an invalid placeholder action, then commit episode."""
        self.add(self.observe(env, observation), np.zeros(16, dtype=np.float32), done=True, valid=False)
        # Avoid forking encoder processes while this process owns a MuJoCo renderer.
        self.dataset.save_episode(parallel_encoding=False)
        index = self.count
        self.count += 1
        return index

    def abort(self):
        """Discard only the current episode's buffered frames/images."""
        self.dataset.clear_episode_buffer()

    def close(self):
        """Flush Parquet episode metadata and statistics for completed episodes."""
        try:
            self.dataset.finalize()
        finally:
            self.dataset.stop_image_writer()
