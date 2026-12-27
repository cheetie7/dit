import json

import pytest
from PIL import Image

from awbc_data.critical_frames import critical_frames
from awbc_training.prepare_critical_frames import main
from test_awbc_data import root


@pytest.mark.parametrize("length, expected", [(4, [0, 2, 3]), (5, [0, 2, 4]), (1, [0])])
def test_order_and_tail(monkeypatch, length, expected):
    from types import SimpleNamespace

    source = SimpleNamespace(cameras=("a", "b", "c"), rows={7: {"timestamp": range(length)}})

    def decode(source, eid):
        for i in range(length):
            yield tuple(Image.new("RGB", (2, 3), (i, j, 0)) for j in range(3))

    monkeypatch.setattr("awbc_data.critical_frames.episode_images", decode)
    frames = list(critical_frames(source, 7, ["c", "a", "b"], 2))
    assert [i for i, _ in frames] == expected
    for i, image in frames:
        assert image.size == (6, 3)
        assert [image.getpixel((x, 0)) for x in (0, 2, 4)] == [(i, j, 0) for j in (2, 0, 1)]


def test_train_manifest(root):
    output = root / "export"
    main(["--set", f"dataset.root={root}", "--set", "dataset.stratify_key=null", "--set", f"output_dir={output}"])
    row = json.loads((output / "frames_manifest.jsonl").read_text())
    eid = row["trajectory_id"]
    assert eid == 1
    assert row["camera_names"] == ["observation.images.top"]
    assert row["num_frames"] == 14
    assert row["frame_indices"] == [0, 2, 4, 6, 8, 10, 12, 13]
    for i, path in zip(row["frame_indices"], row["image_paths"], strict=True):
        assert path == f"frames/episode_{eid:06d}/frame_{i:06d}.jpg"
        with Image.open(output / path) as image:
            assert image.format == "JPEG"
            assert abs(image.getpixel((0, 0))[0] - (20 + i) * 6) < 5
