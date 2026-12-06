"""Run a frozen actor snapshot in the simulator's separate Python process."""

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import traceback
from time import perf_counter

from .checkpoint import atomic_save


SIM_METRICS = ("sim/success_rate", "sim/successes", "sim/completed_episodes", "sim/complete",
               "sim/evaluation_seconds", "sim/best_success_rate", "sim/best_step")


def evaluate_snapshot(trainer):
    config = trainer.config.sim_eval
    parent = trainer.directory / "sim_eval"
    parent.mkdir(exist_ok=True)
    directory = parent / f"step_{trainer.global_step:08d}"
    # A crash between evaluation and training-checkpoint save leaves a result on disk.
    # Keep it as a separate attempt when replaying the saved training cursor.
    attempt = 1
    while directory.exists():
        directory = parent / f"step_{trainer.global_step:08d}_attempt_{attempt:02d}"
        attempt += 1
    directory.mkdir()
    checkpoint = directory / "actor.pt"
    started = perf_counter()
    summary = {"complete": False, "success_rate": None, "successes": 0, "completed_episodes": 0}
    command = []
    stage = "snapshot"
    returncode = None
    try:
        if config.weights == "ema" and trainer.ema is None:
            raise ValueError("sim_eval.weights=ema requires ema.enabled=true")
        atomic_save({
            "policy": trainer.policy.state_dict(),
            "ema": trainer.ema.state_dict() if trainer.ema else None,
            "policy_config": asdict(trainer.policy.config),
            "normalization_stats": trainer.stats, "global_step": trainer.global_step,
        }, checkpoint)
        stage = "build_command"
        command = [
            str(Path(config.python).expanduser().absolute()), "-m", "awbc_training.eval_sim",
            "--checkpoint", str(checkpoint.resolve()), "--weights", config.weights,
            "--mapping", str(Path(config.mapping).resolve()),
            "--simulation-root", str(Path(config.simulation_root).resolve()),
            "--dataset-root", str(Path(trainer.config.dataset.root).resolve()),
            "--device", config.device, "--seed", str(config.seed), "--noise-seed", str(config.noise_seed),
            "--episodes", str(config.episodes), "--max-control-ticks", str(config.max_control_ticks),
            "--output-dir", str((directory / "results").resolve()),
        ]
        stage = "launch"
        with (directory / "stdout.log").open("w") as stdout, (directory / "stderr.log").open("w") as stderr:
            process = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=config.timeout_seconds, check=False)
        returncode = process.returncode
        stage = "read_result"
        if process.returncode != 0:
            raise RuntimeError(f"Simulation evaluation exited with code {process.returncode}; "
                               f"stderr: {(directory / 'stderr.log').absolute()}")
        result_path = directory / "results/summary.json"
        if not result_path.is_file():
            raise FileNotFoundError(f"Simulation evaluation exited with code 0 but summary.json is missing: {result_path}")
        result = json.loads(result_path.read_text())
        if not result["complete"]:
            raise RuntimeError(f"Simulation evaluation incomplete (exit={process.returncode}); see {directory}")
        if (result["completed_episodes"] != config.episodes
                or not 0 <= result["successes"] <= config.episodes
                or result["success_rate"] != result["successes"] / config.episodes):
            raise ValueError("Simulation summary counts and success rate are inconsistent")
        summary.update(result)
    except Exception as error:
        summary["error"] = {"stage": stage, "type": type(error).__name__, "message": str(error)}
        # Parent-side failures (snapshot, executable lookup, timeout) may produce
        # no child output. Always preserve their traceback in a separate log.
        details = traceback.format_exc()
        for name in ("stderr.log", "stdout.log"):
            path = directory / name
            if path.is_file():
                tail = path.read_text(errors="replace")[-8000:]
                if tail.strip():
                    details += f"\n--- {name} (last 8000 characters) ---\n{tail}"
        error_log = directory / "evaluation_error.log"
        error_log.write_text(details)
        trainer.logger.logger.error("Simulation evaluation failed at %s: %s: %s; report: %s; details: %s",
                                    stage, type(error).__name__, error, directory / "evaluation.json", error_log)

    summary.update(global_step=trainer.global_step, evaluation_seconds=perf_counter() - started,
                   command=command, weights=config.weights, returncode=returncode)
    (directory / "evaluation.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return {**{f"sim/{key}": summary[key] for key in ("complete", "success_rate", "successes", "completed_episodes",
                                                   "evaluation_seconds")},
            "sim/result_directory": str(directory.resolve()),
            **({"sim/error": summary["error"],
                "sim/error_log": str((directory / "evaluation_error.log").resolve())} if "error" in summary else {})}
