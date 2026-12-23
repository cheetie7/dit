"""Run offline state feature extraction, matching, baseline estimation and Advantage export."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from . import estimate_state_baseline, export_state_advantage, extract_state_features, match_state_features
from .config import apply_overrides


def run(config, *, resume=False):
    output = Path(config["output_dir"]).resolve()
    dataset = {**config["dataset"], "root": str(Path(config["dataset"]["root"]).resolve())}
    progress = Path(config.get("progress_path") or Path(dataset["root"]) / "boundary_progress_iql.jsonl").resolve()
    if not (Path(dataset["root"]) / "meta/info.json").is_file():
        raise FileNotFoundError(f"LeRobot dataset metadata not found in {dataset['root']}")
    if not progress.is_file():
        raise FileNotFoundError(f"RoboMeter progress labels not found: {progress}")
    horizon, sigma_min = config["action_horizon"], config["sigma_min"]
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("action_horizon must be a positive integer")
    if not math.isfinite(sigma_min) or sigma_min <= 0:
        raise ValueError("sigma_min must be finite and positive")
    device = config["device"]
    retrieval = match_state_features.RetrievalConfig(**{**config["retrieval"], "device": device})

    features = output / "state_features"
    neighbors = output / "state_neighbors"
    baselines = output / "state_baselines"
    advantages = output / "advantages"
    stages = [
        ("1/4 State features", extract_state_features.run,
         {"dataset": dataset, "vision": config["vision"],
          "extraction": {**config["extraction"], "device": device}, "output_dir": str(features)},
         ("state_features.pt", "state_features.metadata.json")),
        ("2/4 State matching", match_state_features.run,
         {"state_features_path": str(features / "state_features.pt"), "progress_path": str(progress),
          "action_horizon": horizon, "retrieval": asdict(retrieval), "output_dir": str(neighbors)},
         ("state_neighbors.pt", "retrieval_report.json")),
        ("3/4 State baseline", estimate_state_baseline.run,
         {"state_neighbors_path": str(neighbors / "state_neighbors.pt"), "action_horizon": horizon,
          "top_k": retrieval.top_k, "output_dir": str(baselines)},
         ("state_baselines.pt", "baseline_report.json")),
        ("4/4 Advantage export", export_state_advantage.run,
         {"state_baselines_path": str(baselines / "state_baselines.pt"), "sigma_min": sigma_min,
          "output_dir": str(advantages)},
         ("advantages.jsonl", "advantages.metadata.json", "advantage_report.json")),
    ]

    snapshot = {**config, "dataset": dataset, "progress_path": str(progress), "output_dir": str(output),
                "progress_sha256": hashlib.sha256(progress.read_bytes()).hexdigest()}
    snapshot_path = output / "pipeline_config.json"
    if resume:
        if json.loads(snapshot_path.read_text()) != snapshot:
            raise ValueError("Resume requires the same pipeline configuration and progress labels; use a new output_dir")
    else:
        output.mkdir(parents=True, exist_ok=False)
        snapshot_path.write_text(json.dumps(snapshot, indent=2) + "\n")

    completed = []
    for name, _, settings, files in stages:
        directory = Path(settings["output_dir"])
        exists = directory.exists()
        if exists and (not all(completed) or not all((directory / file).is_file() for file in files)):
            raise ValueError(f"Incomplete or out-of-order stage cache: {name} at {directory}")
        completed.append(exists)

    for (name, execute, settings, _), done in zip(stages, completed, strict=True):
        if done:
            print(f"[{name}] Reusing {settings['output_dir']}", flush=True)
            continue
        print(f"[{name}]", flush=True)
        execute(settings)

    labels = advantages / "advantages.jsonl"
    print(f"Advantage labels: {labels}\nMetadata: {advantages / 'advantages.metadata.json'}", flush=True)
    return labels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/state_advantage_pipeline.json"))
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--resume", action="store_true", help="Reuse completed stages from the same configuration")
    args = parser.parse_args(argv)
    run(apply_overrides(json.loads(args.config.read_text()), args.overrides), resume=args.resume)


if __name__ == "__main__":
    main()
