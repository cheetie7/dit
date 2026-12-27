"""Episode-local state expansion and labels for policy action windows."""

from bisect import bisect_left

from .advantage import sample_metadata, window_key


def expand_frames(frames, length, before, after):
    states = set()
    for frame in frames:
        if type(frame) is not int or not 0 <= frame < length:
            raise ValueError(f"Invalid frame_index {frame!r} for length {length}")
        states.update(range(max(0, frame - before), min(length, frame + after + 1)))
    return states


def chunk_labels(train, frames, before, after):
    dataset = train.dataset
    horizon = dataset.action_horizon
    states = {eid: expand_frames(indices, len(dataset.source.rows[eid]["action"]), before, after)
              for eid, indices in frames.items()}
    seen = set()
    for index in range(len(train)):
        row = sample_metadata(train, index, horizon)
        key = window_key(row)
        if key in seen:
            raise ValueError(f"Duplicate training window {key}")
        seen.add(key)
        eid, start, _ = key
        candidates = frames[eid]
        pos = bisect_left(candidates, start)
        # On a tie prefer the earlier original key frame.
        nearest = min(candidates[max(0, pos-1):pos+1], key=lambda f: abs(f-start), default=None)
        yield {**row, "valid_length": row["end_timestep"] - start,
               "is_critical": start in states[eid], "nearest_critical_frame": nearest,
               "distance": None if nearest is None else abs(nearest-start)}
