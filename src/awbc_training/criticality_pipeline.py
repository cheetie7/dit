"""Extract training RGB strips, annotate decisions and export policy window labels."""

import argparse
import json
from pathlib import Path

from . import annotate_critical_frames, export_criticality, prepare_critical_frames
from .config import apply_overrides


def run(config, *, resume=False, dry_run=False, export_only=False):
    if export_only:
        return export_criticality.run(config)
    if any(config[stage]["max_episodes"] is not None for stage in ("frames", "vlm")) and not dry_run:
        raise ValueError("Full export requires all training episodes. Use --dry-run for a limited preview.")
    root = Path(config["output_dir"])
    snapshot = root / "extraction_config.json"
    inputs = {"dataset": {**config["dataset"], "root": str(Path(config["dataset"]["root"]).resolve())},
              "frames": config["frames"]}
    if resume and root.exists():
        if not snapshot.exists() or json.loads(snapshot.read_text()) != inputs:
            raise ValueError("Extraction configuration changed or missing. Choose a new output_dir.")
    else:
        prepare_critical_frames.run(config)
        snapshot.write_text(json.dumps(inputs, indent=2) + "\n")

    report = annotate_critical_frames.run(config, resume=resume, dry_run=dry_run)
    if report["failed"] or report["skipped"]:
        raise ValueError(f"Annotation incomplete: failed={report['failed']}, skipped={report['skipped']}")
    if not dry_run:
        return export_criticality.run(config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/criticality_pipeline.json"))
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--resume", action="store_true", help="Reuse extracted images and matching annotations")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Extract and check requests without sending them")
    mode.add_argument("--export-only", action="store_true", help="Recompute labels from existing annotations")
    args = parser.parse_args(argv)
    config = apply_overrides(json.loads(args.config.read_text()), args.overrides)
    run(config, resume=args.resume, dry_run=args.dry_run, export_only=args.export_only)


if __name__ == "__main__":
    main()
