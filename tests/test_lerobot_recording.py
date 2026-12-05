"""Exercise export alignment and official LeRobot v3 files with fake physics."""
import json
import sys
from types import ModuleType

import numpy as np
import pytest

from awbc_training import eval_sim
from awbc_training.lerobot_recording import LeRobotRecording
from awbc_training.sim_mapping import SimulationMapping
from test_eval_sim import FakeEnv, FakePolicy, evaluation


class MemoryDataset:
    """Minimal writer double retaining committed episodes and pending rows."""
    def __init__(self):
        self.pending, self.episodes = [], []

    def add_frame(self, frame):
        self.pending.append(frame)

    def save_episode(self, parallel_encoding):
        assert not parallel_encoding
        self.episodes.append(self.pending)
        self.pending = []

    def clear_episode_buffer(self):
        self.pending = []

    def finalize(self):
        pass

    def stop_image_writer(self):
        pass


@pytest.mark.parametrize('outcome,tick', [('success', 3), ('terminated', 4), ('truncated', 6), (None, 10), ('error', 6)])
def test_recording_alignment_and_abort(evaluation, tmp_path, monkeypatch, outcome, tick):
    config, mapping, metadata = evaluation
    dataset = MemoryDataset()
    module = ModuleType('lerobot.datasets.lerobot_dataset')
    module.LeRobotDataset = type('Writer', (), {'create': staticmethod(lambda **kwargs: dataset)})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    adapter = SimulationMapping(config, mapping, metadata)
    recorder = LeRobotRecording(tmp_path / 'lerobot', adapter, 25)
    env = FakeEnv({(19, tick): outcome})
    result = eval_sim.rollout(env, FakePolicy(config, env), adapter, seed=19, noise_seed=0,
                              action_fps=25, max_control_ticks=tick, recording=recorder)
    recorder.close()
    if outcome == 'error':
        assert result['termination_reason'] == 'error'
        assert not dataset.pending and not dataset.episodes
        return
    assert result['dataset_episode_index'] == 0
    rows = dataset.episodes[0]
    ticks = list(range(0, tick, 4)) + [tick]
    assert len(rows) == len(ticks)
    assert [row['observation.state'][0] for row in rows] == ticks
    for index, row in enumerate(rows[:-1]):
        assert row['annotation.action_valid'][0]
        np.testing.assert_array_equal(row['action'], env.commands[index * 4] + 1000)
        assert row['observation.state'].shape == (44,)
        assert all(row[camera].shape == (4, 6, 3) for camera in adapter.cameras)
    assert rows[-1]['next.done'][0] and not rows[-1]['annotation.action_valid'][0]


def test_official_v3_export_and_training_readback(evaluation, tmp_path):
    """Optional integration: encode real videos, load metadata/Parquet through DiT."""
    pytest.importorskip('lerobot.datasets.lerobot_dataset')
    import av
    import pyarrow.parquet as pq
    from awbc_data.dataset import DatasetSource

    config, mapping, metadata = evaluation
    # Codec statistics need more than the tiny unit-test image dimensions.
    mapping['image_size'] = [64, 64]
    adapter = SimulationMapping(config, mapping)

    class ImageEnv(FakeEnv):
        def sampled_camera_observations(self, *, width, height, **kwargs):
            return {key: np.full((height, width, 3), self.ticks * 10, np.uint8) for key in self.policy_image_keys}

    root = tmp_path / 'lerobot'
    recorder = LeRobotRecording(root, adapter, 25)
    try:
        for seed in (1, 2):
            env = ImageEnv({(seed, 6): 'truncated'})
            result = eval_sim.rollout(env, FakePolicy(config, env), adapter, seed=seed, noise_seed=0,
                                      action_fps=25, max_control_ticks=6, recording=recorder)
            assert result['termination_reason'] == 'truncated', result
    finally:
        recorder.close()
    info = json.loads((root / 'meta/info.json').read_text())
    assert info['codebase_version'] == 'v3.0' and info['total_episodes'] == 2
    assert info['total_frames'] == 6 and info['fps'] == 25
    source = DatasetSource(root)
    assert len(source.rows) == 2 and not source.has_advantage
    for rows in source.rows.values():
        np.testing.assert_array_equal(rows['observation.state'][:, 0], [0, 4, 6])
    videos = list((root / 'videos').rglob('*.mp4'))
    assert len(videos) >= len(adapter.cameras)
    for path in videos:
        with av.open(str(path)) as reader:
            frames = list(reader.decode(video=0))
            assert len(frames) >= 3
            assert abs(float(frames[-1].to_ndarray(format='rgb24').mean()) - 60) < 5
    assert list((root / 'meta/episodes').rglob('*.parquet'))
    table = pq.read_table(next((root / 'data').rglob('*.parquet')))
    assert not table['annotation.action_valid'].to_pylist()[-1]


def test_cli_export_flag_and_failure_records(evaluation, tmp_path, monkeypatch):
    """CLI must export normal failures and discard the following broken episode."""
    config, mapping, metadata = evaluation
    env = FakeEnv({(20, 2): 'truncated', (21, 1): 'error'})
    dataset = MemoryDataset()
    module = ModuleType('lerobot.datasets.lerobot_dataset')
    module.LeRobotDataset = type('Writer', (), {'create': staticmethod(lambda **kwargs: dataset)})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(eval_sim, 'load_policy', lambda *args, **kwargs: FakePolicy(config, env))
    monkeypatch.setattr(eval_sim, 'create_environment', lambda *args: env)
    mapping_path = tmp_path / 'mapping.json'
    mapping_path.write_text(json.dumps(mapping))
    output = tmp_path / 'output'
    status = eval_sim.main(['--checkpoint', str(tmp_path / 'actor.pt'), '--mapping', str(mapping_path),
                           '--action-fps', '25', '--seed', '20', '--episodes', '2',
                           '--save-lerobot', '--output-dir', str(output)])
    assert status == 1 and env.closed
    rows = [json.loads(row) for row in (output / 'rollouts.jsonl').read_text().splitlines()]
    assert rows[0]['dataset_path'] == 'lerobot' and rows[0]['dataset_episode_index'] == 0
    assert 'dataset_path' not in rows[1] and rows[1]['termination_reason'] == 'error'
    assert len(dataset.episodes) == 1 and not dataset.pending
    assert not (output / 'videos').exists()
    assert (output / 'errors.jsonl').read_text().strip()
