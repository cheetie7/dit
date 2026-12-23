"""Frame alignment, camera ordering and train-only state normalization."""

import json
from shutil import copyfile
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from awbc_models.dinov3_encoder import DINOv3Encoder, letterbox
from awbc_training import extract_state_features
from test_awbc_data import root


def test_letterbox_preserves_aspect_ratio():
    for width, height, box in [(640, 480, (0, 28, 224, 196)), (200, 400, (56, 0, 168, 224))]:
        output = letterbox(Image.new("RGB", (width, height), "white"), 224)
        assert output.size == (224, 224)
        assert output.getbbox() == box


def test_encoder_uses_final_cls_and_l2_normalizes():
    class Processor:
        def __call__(self, *, images, do_resize, do_center_crop, return_tensors):
            assert not do_resize and not do_center_crop and return_tensors == "pt"
            assert all(image.size == (224, 224) for image in images)
            return {"pixel_values": torch.zeros(len(images), 3, 224, 224)}

    class Model:
        def __call__(self, *, pixel_values):
            assert not torch.is_grad_enabled()
            values = torch.ones(len(pixel_values), 5, 384)
            values[:, 0, 0] = 2
            return SimpleNamespace(last_hidden_state=values)

    encoder = DINOv3Encoder.__new__(DINOv3Encoder)
    encoder.image_size, encoder.device = 224, "cpu"
    encoder.processor, encoder.model = Processor(), Model()
    embedding = encoder.encode([Image.new("RGB", (32, 20))])
    assert embedding.shape == (1, 384)
    torch.testing.assert_close(embedding.norm(dim=-1), torch.ones(1))
    torch.testing.assert_close(embedding[0, 0], 2 * embedding[0, 1])


def test_cache_all_frames_and_train_only_statistics(root, tmp_path, monkeypatch):
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["observation.images.second"] = {"dtype": "video"}
    info_path.write_text(json.dumps(info))
    copyfile(root / "videos/observation.images.top-0-0.mp4", root / "videos/observation.images.second-0-0.mp4")
    episodes_path = root / "meta/episodes/episodes.parquet"
    episodes = pq.read_table(episodes_path).to_pylist()
    for episode, start in zip(episodes, (1 / 30, 19 / 30)):
        episode.update({"videos/observation.images.second/chunk_index": 0,
                        "videos/observation.images.second/file_index": 0,
                        "videos/observation.images.second/from_timestamp": start})
    pq.write_table(pa.Table.from_pylist(episodes), episodes_path)
    for path in (root / "data").rglob("*.parquet"):
        rows = pq.read_table(path).to_pylist()
        for row in rows:
            row["observation.state"][1] = 3.
        pq.write_table(pa.Table.from_pylist(rows), path)

    class FakeEncoder:
        def __init__(self, **kwargs):
            self.processor = SimpleNamespace(image_mean=[0.5]*3, image_std=[0.5]*3)
            self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash="test-revision"))

        def encode(self, images):
            assert len(images) <= 5
            # Encode brightness in the first coordinate so camera order and timestamp alignment are observable.
            features = torch.zeros(len(images), 384)
            features[:, 0] = torch.tensor([float(np.asarray(image).mean()) / 255 for image in images])
            features[:, 1] = (1 - features[:, 0].square()).sqrt()
            return features

    output = tmp_path / "features"
    config = {"dataset": {"root": str(root), "state_indices": [0, 1], "stratify_key": None,
                          "split_seed": 42, "val_fraction": 0.5},
              "vision": {"model_name": "test", "image_size": 224},
              "extraction": {"batch_size": 5, "device": "cpu"}, "output_dir": str(output)}
    config_path = tmp_path / "state_features.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(extract_state_features, "DINOv3Encoder", FakeEncoder)
    extract_state_features.main(["--config", str(config_path)])
    cache = torch.load(output / "state_features.pt", weights_only=True)
    metadata = json.loads((output / "state_features.metadata.json").read_text())
    assert metadata["camera_names"] == ["observation.images.top", "observation.images.second"]
    assert metadata["train_frames"] == metadata["val_frames"] == 14
    assert metadata["vision"]["model_revision"] == "test-revision"
    assert cache["visual_features"].shape == (28, 2, 384)
    assert cache["proprio_features"].shape == (28, 2)
    assert cache["frame_indices"].tolist() == list(range(14)) * 2
    assert cache["sample_indices"].tolist() == list(range(28))
    torch.testing.assert_close(cache["proprio_features"][:, 1], torch.zeros(28))
    train = cache["episode_ids"] == metadata["train_episode_ids"][0]
    torch.testing.assert_close(cache["proprio_features"][train, 0].mean(), torch.tensor(0.))
    torch.testing.assert_close(cache["proprio_features"][train, 0].std(unbiased=False), torch.tensor(1.))
    assert cache["proprio_features"][~train, 0].abs().mean() > 10
    brightness = cache["visual_features"][:, :, 0]
    assert brightness[0, 0] < brightness[0, 1]
    assert brightness[14, 0] > brightness[14, 1]
    assert brightness[13, 0] < brightness[13, 1]
    assert brightness[27, 0] > brightness[27, 1]
