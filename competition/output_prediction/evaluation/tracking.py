"""Configure W&B for the Halo trainer and log aggregate evaluation scores."""

import argparse
import json
import os
from pathlib import Path

PROJECT = "halo-output-prediction"
MODES = ("online", "offline", "disabled")


def training_tracking(
    directory: Path, *, overrides: dict[str, str] | None = None
) -> tuple[dict[str, str | bool], dict[str, str]]:
    env = {**os.environ, **(overrides or {})}
    mode = env.get("WANDB_MODE", "disabled")
    if mode not in MODES:
        raise ValueError(f"WANDB_MODE must be one of {', '.join(MODES)}")
    if mode == "disabled":
        return {"report_to": "none"}, env

    env.update(
        WANDB_DIR=str(directory),
        WANDB_DISABLE_CODE="true",
        WANDB_DISABLE_GIT="true",
        WANDB_CONSOLE="off",
        WANDB_LOG_MODEL="false",
        WANDB_WATCH="false",
        WANDB_JOB_TYPE="training",
    )
    return {
        "project_name": env.get("WANDB_PROJECT") or PROJECT,
        "report_to": "wandb",
        "generate_eval_examples": False,
        "run_name": f"{directory.name}-train",
    }, env


def log_evaluation(report: dict, settings: dict, seconds: float) -> None:
    mode = os.getenv("WANDB_MODE", "online")
    if mode == "disabled":
        return
    if mode not in MODES:
        raise ValueError(f"WANDB_MODE must be one of {', '.join(MODES)}")

    import wandb  # noqa: PLC0415 — optional for credential-free evaluation

    group = os.getenv("WANDB_RUN_GROUP")
    variant = "adapter" if report["adapter"] else "baseline"
    selection = {
        **{key: report[key] for key in ("base_model", "base_revision", "adapter_revision", "adapter_sha256", "gpu")},
        **{key: settings[key] for key in ("dataset_version", "dataset_manifest_sha256", "seeds")},
    }
    with wandb.init(
        project=os.getenv("WANDB_PROJECT") or PROJECT,
        group=group,
        name=os.getenv("WANDB_NAME") or (f"{group}-{variant}" if group else None),
        job_type=variant,
        mode=mode,
        config=selection,
        settings=wandb.Settings(save_code=False, disable_git=True, console="off"),
    ) as run:
        metrics = {"eval/runtime_seconds": seconds}
        for split, accuracy in report["mean_accuracy"].items():
            metrics[f"eval/{split}/mean_accuracy"] = accuracy
        for seeded in report["runs"]:
            for split, result in seeded["splits"].items():
                for subgroup, counts in result["groups"].items():
                    prefix = f"eval/{split}/seed_{seeded['seed']}/{subgroup}"
                    for key in ("accuracy", "correct", "total"):
                        metrics[f"{prefix}/{key}"] = counts[key]
                    for verdict, count in counts["verdict_counts"].items():
                        metrics[f"{prefix}/{verdict}"] = count
        run.log(metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("seconds", type=float)
    args = parser.parse_args()
    settings = json.loads(Path(__file__).with_name("inference.json").read_text(encoding="utf-8"))
    log_evaluation(json.loads(args.report.read_text(encoding="utf-8")), settings, args.seconds)


if __name__ == "__main__":
    main()
