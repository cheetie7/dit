"""Sample original episode frames and tile selected camera views."""

from PIL import Image

from .state_frames import episode_images


def critical_frames(source, episode_id, cameras, stride):
    columns = [source.cameras.index(name) for name in cameras]
    last = len(source.rows[episode_id]["timestamp"]) - 1
    for index, views in enumerate(episode_images(source, episode_id)):
        if index % stride and index != last:
            continue
        selected = [views[column] for column in columns]
        height = selected[0].height
        if any(image.height != height for image in selected):
            raise ValueError("Horizontal stitching requires equal camera heights")
        canvas = Image.new("RGB", (sum(image.width for image in selected), height))
        left = 0
        for image in selected:
            canvas.paste(image, (left, 0))
            left += image.width
        yield index, canvas
