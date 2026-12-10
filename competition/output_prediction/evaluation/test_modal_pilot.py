"""Exercise Modal pilot orchestration without cloud services or model weights."""

import importlib.util
import io
import json
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from safetensors import SafetensorError
from safetensors.numpy import save_file

from . import evaluate, processes


def load_pilot():
    app = SimpleNamespace(function=lambda **_: lambda func: func, local_entrypoint=lambda: lambda func: func)
    image = SimpleNamespace()
    image.entrypoint = image.env = lambda _: image
    modal = SimpleNamespace(
        App=lambda _: app,
        Image=SimpleNamespace(from_registry=lambda _: image),
        Volume=SimpleNamespace(from_name=lambda *_, **__: SimpleNamespace(commit=Mock())),
        Secret=SimpleNamespace(from_name=lambda *_, **__: None),
        is_local=lambda: False,
    )
    spec = importlib.util.spec_from_file_location("modal_pilot_test", Path(__file__).with_name("modal_pilot.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modal=modal):
        spec.loader.exec_module(module)
    return module


class TestModalPilot(unittest.TestCase):
    def setUp(self):
        self.pilot = load_pilot()

    def test_remote_rejects_invalid_training_and_final_combinations(self) -> None:
        """CONTRACT_SHAPE: rejection."""
        cases = (
            (True, "", True, "Training scores development and regression"),
            (True, str(self.pilot.MOUNT / "adapter"), False, "Training scores development and regression"),
            (False, "", True, "Pass the selected private checkpoint"),
        )
        for train, adapter_path, final, message in cases:
            with (
                self.subTest(train=train, adapter_path=adapter_path, final=final),
                patch.object(self.pilot.shutil, "disk_usage", side_effect=AssertionError("entered run setup")),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.pilot.run_pilot("example", train, adapter_path, final, {"WANDB_MODE": "disabled"})

    def test_training_publishes_after_the_remote_result_returns(self):
        lifecycle = Mock()
        lifecycle.remote.return_value = "/mnt/halo/evaluations/example"
        with (
            patch.dict(self.pilot.os.environ, clear=True),
            patch.object(self.pilot, "run_pilot", Mock(with_options=Mock(return_value=lifecycle))),
            patch.object(self.pilot, "publish_adapter", lifecycle.publish),
            patch("competition.output_prediction.evaluation.publish_adapter.prepare_model_repo", lifecycle.prepare),
            redirect_stdout(io.StringIO()),
        ):
            self.pilot.main("example", train=True, wandb_mode="disabled")
            self.assertEqual([call[0] for call in lifecycle.mock_calls], ["prepare", "remote", "publish"])
            lifecycle.publish.assert_called_once_with("example")

    def test_publish_existing_does_not_start_a_gpu_run(self):
        with (
            patch.object(self.pilot, "run_pilot", Mock()) as pilot,
            patch.object(self.pilot, "publish_adapter") as publish,
        ):
            self.pilot.main("example", publish_existing=True)
            pilot.with_options.assert_not_called()
            publish.assert_called_once_with("example")

    def test_final_run_checks_checkpoint_before_holdout(self):
        """CONTRACT_SHAPE: rejection."""
        with tempfile.TemporaryDirectory() as temp:
            mount = Path(temp).resolve()
            checkpoint = mount / "adapter"
            checkpoint.mkdir()
            tracking = {"WANDB_MODE": "disabled"}
            with (
                patch.object(self.pilot, "MOUNT", mount),
                patch.object(self.pilot, "REMOTE", evaluate.ROOT.parents[2]),
                patch.object(self.pilot, "run_command") as run,
            ):
                with self.assertRaisesRegex(ValueError, "Missing or empty checkpoint file"):
                    self.pilot.run_pilot("example", False, str(checkpoint), True, tracking)
                settings = json.loads((evaluate.ROOT / "inference.json").read_text())
                (checkpoint / "adapter_config.json").write_text(
                    json.dumps({"base_model_name_or_path": settings["model"], "revision": settings["model_revision"]})
                )
                (checkpoint / "adapter_model.safetensors").write_bytes(b"truncated checkpoint")
                with self.assertRaises(SafetensorError):
                    self.pilot.run_pilot("example", False, str(checkpoint), True, tracking)
            run.assert_not_called()
            self.assertFalse((mount / "evaluations").exists())

    def test_wandb_error_and_timeout_leave_both_scores_published(self):
        started = []
        cache_paths = set()
        deadlines = set()
        results = {"mean_accuracy": {"final_eval": 0.5}}

        def run(command, deadline, timeout, *, stdout, **_):
            deadlines.add(deadline)
            if command[2] == f"{self.pilot.EVALUATION}.verify_halo_prompt_parity":
                self.assertEqual(
                    command[3:],
                    [
                        "--recipe",
                        str(self.pilot.REMOTE / self.pilot.PACKAGE / self.pilot.PILOT_RECIPE),
                        "--include-final",
                    ],
                )
            if command[2] == f"{self.pilot.EVALUATION}.evaluate":
                self.assertEqual(command[3:8], ["--hub-dataset", "--split", "final_eval", "--split", "regression"])
                self.assertNotIn("--wandb", command)
                kind = "adapter" if "--adapter-path" in command else "baseline"
                self.assertEqual("--hub-cache-only" in command, kind == "adapter")
                cache_paths.add(Path(command[command.index("--hub-cache-dir") + 1]))
                started.append(kind)
                stdout.write(json.dumps(results))
            if command[2] == f"{self.pilot.EVALUATION}.tracking":
                self.pilot.volume.commit.assert_called_once()
                self.assertEqual(timeout, self.pilot.TRACKING_TIMEOUT_SECONDS)
                for name in ("baseline.json", "adapter.json", "timing.json"):
                    self.assertTrue((destination / name).is_file())
                name = Path(command[3]).stem
                started.append(f"tracking-{name}")
                if name == "baseline":
                    raise subprocess.CalledProcessError(1, command)
                raise subprocess.TimeoutExpired(command, timeout)

        with tempfile.TemporaryDirectory() as temp:
            mount = Path(temp).resolve()
            checkpoint = mount / "adapter"
            checkpoint.mkdir()
            settings = json.loads((evaluate.ROOT / "inference.json").read_text())
            (checkpoint / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": settings["model"], "revision": settings["model_revision"]})
            )
            save_file({"adapter.weight": np.zeros(1, dtype=np.float32)}, checkpoint / "adapter_model.safetensors")
            destination = mount / "evaluations" / "example"
            errors = io.StringIO()
            with (
                patch.object(self.pilot, "MOUNT", mount),
                patch.object(self.pilot, "REMOTE", evaluate.ROOT.parents[2]),
                patch.object(self.pilot.shutil, "disk_usage", return_value=SimpleNamespace(free=26 * 1024**3)),
                patch.object(self.pilot.subprocess, "check_output", return_value="H100, 80000, test"),
                patch.object(self.pilot, "run_command", side_effect=run),
                redirect_stdout(io.StringIO()),
                redirect_stderr(errors),
            ):
                result = self.pilot.run_pilot("example", False, str(mount / "adapter"), True, {"WANDB_MODE": "online"})
            self.assertEqual(len(cache_paths), 1)
            self.assertFalse(next(iter(cache_paths)).exists())
            self.assertEqual(result, str(destination))
            self.assertEqual(json.loads((destination / "baseline.json").read_text()), results)
            self.assertEqual(json.loads((destination / "adapter.json").read_text()), results)
            self.assertEqual(list(destination.glob("*.partial.json")), [])
            self.assertIn("CalledProcessError", (destination / "baseline-tracking.log").read_text())
            self.assertIn("TimeoutExpired", (destination / "adapter-tracking.log").read_text())
            self.assertIn("CalledProcessError", errors.getvalue())
            self.assertIn("TimeoutExpired", errors.getvalue())

        self.assertEqual(started, ["baseline", "adapter", "tracking-baseline", "tracking-adapter"])
        self.assertEqual(len(deadlines), 1)
        self.assertEqual(self.pilot.volume.commit.call_count, 2)

    def test_timeout_uses_remaining_budget_and_kills_group_before_reaping(self):
        command = ["trainer"]
        child = MagicMock()
        child.__enter__.return_value = child
        child.pid = 42
        child.wait.side_effect = subprocess.TimeoutExpired(command, 2)

        with (
            patch.object(processes.time, "monotonic", return_value=8.0),
            patch.object(processes.subprocess, "Popen", return_value=child) as popen,
            patch.object(processes.os, "killpg") as kill_group,
        ):
            child.__exit__.side_effect = lambda *_: kill_group.assert_called_once_with(42, signal.SIGKILL)
            with self.assertRaises(subprocess.TimeoutExpired):
                processes.run_command(command, 10, 270, cwd=self.pilot.REMOTE)
            with self.assertRaises(subprocess.TimeoutExpired):
                processes.run_command(command, 8, 270, cwd=self.pilot.REMOTE)

        popen.assert_called_once_with(command, cwd=self.pilot.REMOTE, start_new_session=True)
        child.wait.assert_called_once_with(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
