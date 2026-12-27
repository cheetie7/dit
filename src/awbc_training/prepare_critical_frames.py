"""Export training episode RGB strips for offline key-frame recognition."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tqdm.auto import tqdm

from awbc_data import DatasetSource
from awbc_data.critical_frames import critical_frames
from .config import DatasetConfig, apply_overrides
from .data import split_episodes


def run(config):
    dataset = DatasetConfig(**config["dataset"])
    if not dataset.root:
        raise ValueError("Set dataset.root with --set dataset.root=/path/to/dataset")
    output = Path(config["output_dir"])
    if output.exists():
        raise FileExistsError(f"Choose a new output_dir: {output}")
    frames = config["frames"]
    stride, quality, limit = frames["frame_stride"], frames["jpeg_quality"], frames["max_episodes"]
    if type(stride) is not int or stride < 1:
        raise ValueError("frame_stride must be a positive integer")
    if type(quality) is not int or not 1 <= quality <= 100:
        raise ValueError("jpeg_quality must be an integer in [1, 100]")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("max_episodes must be null or a positive integer")

    source = DatasetSource(dataset.root, state_indices=dataset.state_indices, action_indices=dataset.action_indices)
    train, _, _, _ = split_episodes(source, dataset)
    episodes = sorted(train)[:limit]
    if not episodes:
        raise ValueError("No training episodes")
    cameras = frames["camera_names"]
    if cameras is None:
        cameras = list(source.cameras)
    if (not isinstance(cameras, list) or not cameras or any(name not in source.cameras for name in cameras)
            or len(set(cameras)) != len(cameras)):
        raise ValueError(f"camera_names must be distinct entries from {source.cameras}")

    total_bytes = total_images = 0
    sizes = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "export"
        staging.mkdir()
        with (staging / "frames_manifest.jsonl").open("w", encoding="utf-8") as manifest:
            for eid in tqdm(episodes, desc="Extracting training frames", unit="episode"):
                directory = staging / "frames" / f"episode_{eid:06d}"
                directory.mkdir(parents=True)
                indices, paths = [], []
                for index, image in critical_frames(source, eid, cameras, stride):
                    path = directory / f"frame_{index:06d}.jpg"
                    image.save(path, quality=quality)
                    total_bytes += path.stat().st_size
                    sizes.add(image.size)
                    indices.append(index)
                    paths.append(path.relative_to(staging).as_posix())
                total_images += len(indices)
                record = dict(trajectory_id=eid, num_frames=len(source.rows[eid]["timestamp"]),
                              frame_stride=stride, camera_names=cameras, frame_indices=indices, image_paths=paths)
                manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
        staging.rename(output)

    count = len(episodes)
    print(f"轨迹数量 {count}\n相机从左到右 {' → '.join(cameras)}")
    print("拼接分辨率", ", ".join(f"{w}×{h}" for w, h in sorted(sizes)))
    print(f"平均每条轨迹 {total_images/count:.2f} 张，{total_bytes/count/2**20:.2f} MiB")
    print(f"图片总大小 {total_bytes/2**20:.2f} MiB\n清单 {output / 'frames_manifest.jsonl'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/criticality_pipeline.json"))
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    run(apply_overrides(json.loads(args.config.read_text()), args.overrides))


if __name__ == "__main__":
    main()
