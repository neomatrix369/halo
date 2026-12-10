"""Label generated candidates with five isolated CPython executions apiece."""

import json
import subprocess
import sys
from tempfile import TemporaryDirectory

from .generator import GENERATOR_VERSION, generate_candidates, parse_generation_args

PYTHON_VERSION = (3, 12, 16)
RUNS = 5
TIMEOUT_SECONDS = 2
MEMORY_BYTES = 128 * 1024 * 1024
CHILD = f"""\
import resource
import sys

if sys.platform == "darwin":
    resource.setrlimit(resource.RLIMIT_CPU, ({TIMEOUT_SECONDS}, {TIMEOUT_SECONDS}))
else:
    resource.setrlimit(resource.RLIMIT_AS, ({MEMORY_BYTES}, {MEMORY_BYTES}))
exec(compile(sys.stdin.buffer.read(), "<candidate>", "exec"), {{"__name__": "__main__"}})
"""


def require_python_version() -> str:
    """Return the pinned interpreter's exact python -VV string or raise."""
    if sys.implementation.name != "cpython" or sys.version_info[:3] != PYTHON_VERSION:
        version = ".".join(map(str, PYTHON_VERSION))
        raise SystemExit(f"Labeling requires CPython {version}; use that interpreter to run labeler.py.")
    return subprocess.check_output([sys.executable, "-I", "-VV"], text=True).rstrip("\n")


def run_snippet(code: str) -> tuple[str | None, str | None]:
    """Run trusted generated code and return exact stdout or an exclusion reason."""
    with TemporaryDirectory(prefix="pilot-") as directory:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-X", "utf8", "-c", CHILD],
                input=code.encode("utf-8"),
                capture_output=True,
                cwd=directory,
                env={"HOME": directory, "TMPDIR": directory},
                timeout=TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, f"timeout ({TIMEOUT_SECONDS}s)"
    stderr = result.stderr.decode("utf-8", errors="replace").splitlines()
    if result.returncode != 0:
        detail = f": {stderr[-1]}" if stderr else ""
        return None, f"execution_error (exit {result.returncode}){detail}"
    if stderr:
        return None, f"unexpected_stderr: {stderr[-1]}"
    try:
        return result.stdout.decode("utf-8"), None
    except UnicodeDecodeError:
        return None, "invalid_stdout_encoding"


def label_candidate(candidate: dict[str, str], *, seed: int, python_version: str) -> dict:
    """Compare complete stdout across all runs before projecting the answer."""
    outputs = []
    reasons = []
    for run in range(1, RUNS + 1):
        stdout, error = run_snippet(candidate["code"])
        if error is None:
            outputs.append(stdout)
        else:
            reasons.append(f"run {run}: {error}")
    if len(set(outputs)) > 1:
        reasons.append("inconsistent_stdout")

    answer = ""
    if not reasons:
        stdout = outputs[0]
        answer = stdout.partition("\n")[0] if candidate["target_mode"] == "first_line" else stdout.removesuffix("\n")

    return {
        "id": candidate["id"],
        "family": candidate["family"],
        "source": "generated",
        "level": None,
        "question": candidate["question"],
        "code": candidate["code"],
        "target_mode": candidate["target_mode"],
        "answer": answer,
        "original_label": None,
        "runs": RUNS,
        "outputs_consistent": not reasons,
        "status": "excluded" if reasons else "kept",
        "exclusion_reason": "; ".join(reasons) if reasons else None,
        "python_version": python_version,
        "provenance": f"Original pilot generator v{GENERATOR_VERSION}, seed={seed}, family={candidate['family']}",
        "license": "Halo License (repository LICENSE)",
    }


if __name__ == "__main__":
    args = parse_generation_args(__doc__)
    python_version = require_python_version()
    for row in generate_candidates(args.seed, args.n):
        sys.stdout.write(json.dumps(label_candidate(row, seed=args.seed, python_version=python_version)) + "\n")
