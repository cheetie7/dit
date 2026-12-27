"""Join offline VLM decisions to training chunk starts without decoding observations."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from awbc_data.criticality import chunk_labels
from .config import DatasetConfig, apply_overrides
from .data import prepare_datasets


def read_records(path):
    content = path.read_bytes()
    records = {}
    for line in content.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        eid = row["trajectory_id"]
        if type(eid) is not int or eid < 0 or eid in records:
            raise ValueError(f"{path.name}: duplicate or invalid trajectory_id {eid!r}")
        records[eid] = row
    return records, hashlib.sha256(content).hexdigest()


def load_frames(root, source, split):
    rows, digest = read_records(root / "critical_frames.jsonl")
    train = set(split["train_episodes"])
    problems = []
    missing = train - rows.keys()
    if missing:
        problems.append(f"Missing training annotations: {sorted(missing)}")
    if rows.keys() - train:
        problems.append(f"Validation or unknown episodes: {sorted(rows.keys() - train)}")
    origin = {"path": str(root / "critical_frames.jsonl"), "sha256": digest}
    report_path = root / "annotation_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_bytes())
        origin["model"] = report["model"]
        for status in ("failed", "skipped"):
            ids = [item["trajectory_id"] for item in report[status]]
            if ids:
                problems.append(f"{status}: {ids}")
        if set(report["completed"]) != set(rows):
            problems.append(f"Report mismatch: {sorted(set(report['completed']) ^ set(rows))}")
    if problems:
        raise ValueError("; ".join(problems))

    manifest = root / "frames_manifest.jsonl"
    inputs = None
    if manifest.exists():
        inputs, origin["manifest_sha256"] = read_records(manifest)
    frames = {}
    for eid, row in rows.items():
        length = len(source.rows[eid]["action"])
        items = row.get("critical_frames")
        if not isinstance(items, list):
            raise ValueError(f"Episode {eid}: expected critical_frames list")
        if inputs is not None:
            if eid not in inputs or inputs[eid]["num_frames"] != length:
                raise ValueError(f"Episode {eid}: manifest length or ID mismatch")
            allowed = set(inputs[eid]["frame_indices"])
        else:
            allowed = range(length)
        indices = set()
        for item in items:
            index = item.get("frame_index") if isinstance(item, dict) else None
            if type(index) is not int or not 0 <= index < length or index not in allowed:
                raise ValueError(f"Episode {eid}: invalid frame_index {index!r}")
            indices.add(index)
        frames[eid] = sorted(indices)
    return frames, origin


def summarize(frames, counts, critical):
    total = sum(counts.values())
    hits = sum(critical.values())
    if not total:
        raise ValueError("No training chunks")
    p = hits / total
    n_frames = sum(map(len, frames.values()))
    return dict(train_episodes=len(frames), critical_frames=n_frames,
                mean_critical_frames=n_frames / len(frames),
                episodes_without_critical_frames=sum(not indices for indices in frames.values()),
                train_chunks=total, critical_chunks=hits, ordinary_chunks=total-hits, critical_fraction=p,
                episode_critical_fraction={str(e): critical[e]/counts[e] if counts[e] else None for e in sorted(frames)},
                theoretical_critical_fraction={str(m): m*hits/(m*hits + total-hits) for m in (2, 3, 4, 5, 10)})


def run(config):
    root = Path(config["output_dir"]).resolve()
    dataset = DatasetConfig(**config["dataset"])
    horizon = config["action_horizon"]
    before, after = config["criticality"]["window_before"], config["criticality"]["window_after"]
    if not dataset.root:
        raise ValueError("Specify --set dataset.root=/path/to/dataset")
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("action_horizon must be a positive integer")
    if any(type(n) is not int or n < 0 for n in (before, after)):
        raise ValueError("window_before and window_after must be nonnegative integers")
    # Policy preparation builds the split, action_windows and optional training subset lazily for RGB.
    train, _, _, split = prepare_datasets(dataset, None, action_horizon=horizon)
    frames, origin = load_frames(root, train.dataset.source, split)
    counts, critical = Counter(), Counter()
    with TemporaryDirectory(dir=root) as temp:
        labels = Path(temp) / "critical_chunks.jsonl"
        with labels.open("w", encoding="utf-8") as stream:
            for row in chunk_labels(train, frames, before, after):
                counts[row["trajectory_id"]] += 1
                critical[row["trajectory_id"]] += int(row["is_critical"])
                stream.write(json.dumps(row) + "\n")
        if sum(counts.values()) != len(train):
            raise ValueError("Criticality label count differs from policy training subset")
        report = summarize(frames, counts, critical)
        metadata = dict(dataset_root=str(Path(dataset.root).resolve()), split=split, action_horizon=horizon,
                        train_stride=train.dataset.stride, criticality=config["criticality"], annotation_source=origin,
                        record_count=len(train), labels_sha256=hashlib.sha256(labels.read_bytes()).hexdigest())
        for name, value in (("critical_chunks.metadata.json", metadata), ("criticality_report.json", report)):
            (Path(temp) / name).write_text(json.dumps(value, indent=2) + "\n")
        for path in Path(temp).iterdir():
            path.replace(root / path.name)
    print(json.dumps(report, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/criticality_pipeline.json"))
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    run(apply_overrides(json.loads(args.config.read_text()), args.overrides))


if __name__ == "__main__":
    main()
