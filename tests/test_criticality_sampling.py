import hashlib
import json

import pytest
import torch
from torch.utils.data import Subset

from awbc_data.advantage import AdvantageDataset, window_metadata
from awbc_models.advantage_weighting import AdvantageNormalizer, AdvantageWeighting
from awbc_training.config import CriticalitySamplingConfig, ExperimentConfig
from awbc_training.criticality_sampling import CriticalitySampling
from awbc_training.trainer import Trainer
from test_advantage_weighting import SyntheticWindows, provider, tiny_policy
from test_training import trainer


SPLIT = {"train_episodes": [0], "val_episodes": [1]}


def export(tmp_path, flags=(True, False)):
    labels = tmp_path / "labels.jsonl"
    sidecar = tmp_path / "meta.json"
    rows = [{**window_metadata(0, t, length), "valid_length": length, "is_critical": flag}
            for (t, length), flag in zip([(0, 10), (10, 3)], flags)]
    labels.write_text("".join(json.dumps(row)+"\n" for row in reversed(rows)))
    sidecar.write_text(json.dumps(dict(split=SPLIT, action_horizon=10, train_stride=10,
                                       record_count=len(rows), labels_sha256=hashlib.sha256(labels.read_bytes()).hexdigest())))
    return CriticalitySamplingConfig(True, str(labels), str(sidecar))


def windows():
    data = SyntheticWindows()
    data.action_horizon = data.stride = 10
    data.source.rows = {0: {"action": range(14)}}
    return data


def test_alignment(tmp_path):
    cfg = export(tmp_path)
    wrapped = AdvantageDataset(Subset(windows(), [1, 0]), provider())
    assert CriticalitySampling(cfg, wrapped, SPLIT).weights.tolist() == [1., 3.]
    assert CriticalitySampling(cfg, Subset(wrapped, [1]), SPLIT).weights.tolist() == [3.]


@pytest.mark.parametrize("error", ["Missing", "Duplicate", "valid_length", "is_critical", "train_stride",
                                   "action_horizon", "train_episodes"])
def test_bad_labels(tmp_path, error):
    cfg = export(tmp_path)
    rows = list(map(json.loads, (tmp_path / "labels.jsonl").read_text().splitlines()))
    if error == "Missing":
        rows.pop()
    elif error == "Duplicate":
        rows.append(rows[0])
    elif error in ("valid_length", "is_critical"):
        rows[0][error] = 1
    elif error == "train_episodes":
        with pytest.raises(ValueError, match=error):
            CriticalitySampling(cfg, windows(), dict(train_episodes=[1], val_episodes=[0]))
        return
    else:
        data = windows()
        setattr(data, "stride" if error == "train_stride" else error, 5)
        with pytest.raises(ValueError, match=error):
            CriticalitySampling(cfg, data, SPLIT)
        return
    (tmp_path / "labels.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="Invalid" if error == "is_critical" else error):
        CriticalitySampling(cfg, windows(), SPLIT)


@pytest.mark.parametrize("m", [0, -1, float("nan"), float("inf"), True])
def test_invalid_multiplier(m):
    with pytest.raises(ValueError):
        CriticalitySamplingConfig(critical_multiplier=m)


@pytest.mark.parametrize("m", [1., 3.])
def test_distribution(tmp_path, m):
    run = trainer(tmp_path, "order", n=20000)
    seed = run.config.training.seed

    def flat():
        return [i for batch in run.epoch_batches() for i in batch]

    assert flat() == torch.randperm(20000, generator=torch.Generator().manual_seed(seed)).tolist()
    cfg = export(tmp_path)
    cfg.critical_multiplier = m
    run.sampling = CriticalitySampling(cfg, Subset(windows(), [0, 1]*10000), SPLIT)
    order = flat()
    assert len(order) == 20000 and len(set(order)) < 20000
    assert flat() == order
    assert sum(i % 2 == 0 for i in order)/len(order) == pytest.approx(m/(m+1), abs=.015)
    run.epoch += 1
    assert flat() != order
    run.config.training.overfit_one_batch = True
    assert flat() == list(range(20000))


@pytest.mark.parametrize("flags", [(False, False), (True, True), (True, False)])
def test_cpu_resume_and_loss(tmp_path, flags):
    cfg = ExperimentConfig()
    cfg.criticality_sampling = export(tmp_path, flags)
    cfg.training.objective = "awr_fm"
    cfg.training.batch_size = 1
    cfg.training.num_workers = 0
    cfg.training.max_updates = 1
    cfg.amp.enabled = cfg.logging.use_wandb = False
    cfg.scheduler.warmup_steps = 0
    cfg.advantage_weighting.enabled = True
    train = AdvantageDataset(windows(), provider())
    val = AdvantageDataset(SyntheticWindows(1), provider())

    def create(state=None):
        model, stats = tiny_policy()
        weighting = AdvantageWeighting(AdvantageNormalizer.fit(train.advantages))
        return Trainer(cfg, model, train, val, stats, SPLIT, tmp_path, torch.device("cpu"),
                       resume_state=state, weighting=weighting)

    run = create()
    batches = run.epoch_batches()
    weights = []

    def capture(module, args, kwargs):
        weights.append(kwargs.get("sample_weight"))

    handle = run.policy.register_forward_pre_hook(capture, with_kwargs=True)
    run.fit()
    handle.remove()
    torch.testing.assert_close(weights[0], run.weighting(train.advantages[batches[0]]))
    assert list(run.loader(val, validation=True).batch_sampler) == [[0, 1]]
    state = torch.load(tmp_path / "checkpoints/latest_checkpoint.pt", weights_only=False, map_location="cpu")
    resumed = create(state)
    assert resumed.batch_in_epoch == 1
    assert resumed.epoch_batches()[resumed.batch_in_epoch:] == batches[1:]
    cfg.training.max_updates = 2
    resumed.fit()
    logs = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    metrics = [line for line in logs if "sampling/actual_critical_ratio" in line][-1]
    assert metrics["sampling/actual_critical_ratio"] == sum(flags[b[0]] for b in batches)/2
    assert metrics["sampling/unique_sample_ratio"] == len(set(b[0] for b in batches))/2
    export(tmp_path, tuple(not flag for flag in flags))
    with pytest.raises(ValueError, match="sampling"):
        create(state)


def test_legacy_resume(tmp_path):
    run = trainer(tmp_path, "legacy")
    state = run.state_dict()
    state.pop("sampling_fingerprint")
    state["config"].pop("criticality_sampling")
    restored = trainer(tmp_path, "restored", state=state)
    assert restored.epoch_batches() == run.epoch_batches()


def test_config_baseline():
    from dataclasses import asdict

    config = ExperimentConfig.from_json("configs/critical_fm.json", ["criticality_sampling.critical_multiplier=5"])
    assert config.criticality_sampling.critical_multiplier == 5
    baseline = ExperimentConfig.from_json("configs/fm.json")
    assert not baseline.criticality_sampling.enabled
    config.experiment_name = baseline.experiment_name
    config.dataset.root = baseline.dataset.root
    config.criticality_sampling = baseline.criticality_sampling
    assert asdict(config) == asdict(baseline)
