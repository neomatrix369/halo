"""Run a Modal stage within its deadline and stop its descendants on failure."""

import os
import signal
import subprocess
import time
from contextlib import suppress


class DeadlineExceededBeforeStart(subprocess.TimeoutExpired):
    """The deadline expired before spawning the child."""


def run_command(command: list[str], deadline: float, timeout: float, **kwargs) -> None:
    started = time.monotonic()
    stage_deadline = min(deadline, started + timeout)
    if stage_deadline <= started:
        raise DeadlineExceededBeforeStart(command, 0)
    with subprocess.Popen(command, start_new_session=True, **kwargs) as child:
        try:
            returncode = child.wait(timeout=max(0.0, stage_deadline - time.monotonic()))
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
