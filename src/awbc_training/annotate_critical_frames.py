"""Annotate complete training trajectories from a stage-one JPEG manifest."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

from tqdm.auto import tqdm

from . import deepseek_client as api
from .config import apply_overrides


def validate(result, indices):
    if not isinstance(result, dict) or not isinstance(result.get("critical_frames"), list):
        raise ValueError("Expected a critical_frames list")
    unique = {}
    for item in result["critical_frames"]:
        if not isinstance(item, dict):
            raise ValueError("Expected a frame object")
        index = item.get("frame_index")
        if type(index) is not int or index not in indices:
            raise ValueError("Invalid or unknown frame_index")
        if any(not isinstance(item.get(k), str) or not item[k].strip() for k in ("event", "reason")):
            raise ValueError("Expected nonempty event and reason")
        unique.setdefault(index, dict(frame_index=index, event=item["event"], reason=item["reason"]))
    return [unique[i] for i in sorted(unique)]


def save(path, content):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(content)
    Path(stream.name).replace(path)


def request_for(row, root, template, config):
    names, stride = row["camera_names"], row["frame_stride"]
    indices, paths = row["frame_indices"], row["image_paths"]
    if (not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names)
            or type(stride) is not int or stride <= 0 or not isinstance(indices, list) or not indices
            or any(type(i) is not int or i < 0 for i in indices) or len(set(indices)) != len(indices)
            or not isinstance(paths, list) or len(paths) != len(indices)):
        raise ValueError("Invalid camera names, stride or frame/path alignment")
    prompt = template.replace("{camera_names}", ", ".join(names)).replace("{frame_stride}", str(stride))
    pairs = sorted(zip(indices, paths, strict=True))
    if len(pairs) > api.MAX_IMAGES:
        raise api.TooLarge(f"{len(pairs)} images exceed {api.MAX_IMAGES}")
    files = []
    for index, relative in pairs:
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() != ".jpg":
            raise ValueError("Expected a JPEG inside output_dir")
        files.append((index, path))
    body, payload = api.build_request(config, prompt, files)
    digest = hashlib.sha256(payload)
    digest.update(api.serialize([config["base_url"], row["trajectory_id"], names, stride, pairs]))
    print(f"Episode {row['trajectory_id']}: {len(files)} images, {len(payload)} bytes "
          f"({len(payload)/2**20:.2f} MiB), {' → '.join(names)}, frames {min(indices)}–{max(indices)}")
    return body, digest.hexdigest()


def cached(path, eid, fingerprint, indices):
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (isinstance(record, dict) and record.get("fingerprint") == fingerprint
                and record.get("trajectory_id") == eid and type(record.get("trajectory_id")) is int):
            return validate(record, indices)
    except ValueError:
        pass
    return None


def annotate(client, body, indices, retries):
    for attempt in range(retries + 1):
        try:
            return validate(api.complete(client, body), indices)
        except Exception as error:
            if attempt == retries or isinstance(error, api.TooLarge) or getattr(error, "status_code", None) in (
                    400, 401, 403, 404, 413, 422):
                raise
            sleep(min(2**attempt, 30))


def run(config, *, resume=False, dry_run=False):
    root = Path(config["output_dir"]).resolve()
    vlm = config["vlm"]
    limit, retries = vlm["max_episodes"], vlm["max_retries"]
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("max_episodes must be null or a positive integer")
    if type(retries) is not int or retries < 0:
        raise ValueError("max_retries must be a nonnegative integer")
    template = Path(vlm["prompt_path"]).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in (root / "frames_manifest.jsonl").read_text().splitlines() if line.strip()]
    ids = [row["trajectory_id"] for row in rows]
    if any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected unique nonnegative integer trajectory IDs")
    rows = rows[:limit]
    directory = root / "annotations"
    if not dry_run:
        if not os.getenv(vlm["api_key_env"]):
            raise ValueError(f"Set {vlm['api_key_env']} before annotation")
        directory.mkdir(exist_ok=True)

    report = dict(model=vlm["model"], total=len(rows), completed=[], reused=[], failed=[], skipped=[])
    records = []
    with ExitStack() as stack:
        client = None
        for row in tqdm(rows, desc="Preparing" if dry_run else "Annotating"):
            eid = row["trajectory_id"]
            path = directory / f"episode_{eid:06d}.json"
            try:
                body, fingerprint = request_for(row, root, template, vlm)
                if dry_run:
                    continue
                indices = set(row["frame_indices"])
                frames = cached(path, eid, fingerprint, indices) if resume else None
                if frames is None:
                    if client is None:
                        client = stack.enter_context(api.connect(vlm))
                    frames = annotate(client, body, indices, retries)
                    save(path, json.dumps({"trajectory_id": eid, "critical_frames": frames, "model": vlm["model"], "fingerprint": fingerprint},
                                          ensure_ascii=False, indent=2) + "\n")
                else:
                    report["reused"].append(eid)
                records.append(dict(trajectory_id=eid, critical_frames=frames))
                report["completed"].append(eid)
            except api.TooLarge as error:
                report["skipped"].append(dict(trajectory_id=eid, reason=str(error)))
                tqdm.write(f"Skipped episode {eid}: {error}")
            except Exception as error:
                reason = type(error).__name__
                if getattr(error, "status_code", None):
                    reason += f" HTTP {error.status_code}"
                report["failed"].append(dict(trajectory_id=eid, reason=reason))
                tqdm.write(f"Failed episode {eid}: {reason}")
    if not dry_run:
        save(root / "critical_frames.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        save(root / "annotation_report.json", json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/criticality_pipeline.json"))
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = apply_overrides(json.loads(args.config.read_text()), args.overrides)
    report = run(config, resume=args.resume, dry_run=args.dry_run)
    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
