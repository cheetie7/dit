"""Sequential, timestamp-aligned RGB observations for offline state features."""

from contextlib import ExitStack

import av


def _aligned_frames(container, targets, fps):
    stream = container.streams.video[0]
    container.seek(int(targets[0] / stream.time_base), stream=stream, backward=True)
    decoded = ((float(frame.pts * stream.time_base), frame)
               for frame in container.decode(stream) if frame.pts is not None)
    previous = None
    current = next(decoded, None)
    for target in targets:
        while current is not None and current[0] < target:
            previous, current = current, next(decoded, None)
        candidates = [item for item in (previous, current) if item is not None]
        if not candidates:
            raise ValueError(f"No video frames decoded from {container.name}")
        seconds, frame = min(candidates, key=lambda item: abs(item[0] - target))
        if abs(seconds - target) > 0.5 / fps + 1e-3:
            raise ValueError(f"Video alignment failed: {container.name}, target={target}, decoded={seconds}")
        yield frame.to_image()


def episode_images(source, episode_id):
    """Yield one camera-ordered tuple of RGB frames for each numeric row, including the terminal row."""
    rows = source.rows[episode_id]
    episode = source.episodes[episode_id]
    offsets = rows["timestamp"] - rows["timestamp"][0]
    with ExitStack() as stack:
        cameras = []
        for camera in source.cameras:
            prefix = f"videos/{camera}"
            path = source.root / source.info["video_path"].format(
                video_key=camera, chunk_index=episode[f"{prefix}/chunk_index"],
                file_index=episode[f"{prefix}/file_index"])
            container = stack.enter_context(av.open(str(path)))
            targets = float(episode[f"{prefix}/from_timestamp"]) + offsets
            cameras.append(_aligned_frames(container, targets, source.fps))
        yield from zip(*cameras, strict=True)
