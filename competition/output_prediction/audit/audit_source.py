"""Verify and audit the supplied py_bug_trace release on Linux with CPython 3.12."""

import argparse
import hashlib
import io
import json
import logging
import re
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

logger = logging.getLogger(__name__)

ARCHIVE_SHA256 = "9db9663ada941a097febeb92634e1bc378659764cf076d6c046ba8d0d8f51ac2"
ARCHIVE_ROOT = "py_bug_trace_dataset/"
TIMEOUT_SECONDS = 3
MEMORY_BYTES = 256 * 1024 * 1024
REVIEWED_EXCLUSIONS = {
    "timer-execution-order": "Zero-delay timer and main thread are not ordered by synchronization.",
    "thread-race-counter": "Unsynchronized shared counter; the absence of lost updates is not a Python guarantee.",
}
SOURCE_ASSUMPTIONS = {
    "asyncio-yield-before-finish": "Uses the default CPython asyncio event loop with a non-eager task factory.",
}


def requested_output(stdout: str, target_mode: str) -> str:
    """Project to the first line or remove exactly one trailing LF from full stdout."""
    if target_mode == "full_stdout":
        return stdout.removesuffix("\n")
    if target_mode == "first_line":
        return stdout.partition("\n")[0]
    raise ValueError(f"Unknown target_mode: {target_mode!r}")


def load_source(archive_path: Path) -> list[dict]:
    """Read the reviewed release and verify every payload member against the manifest."""
    payload = archive_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"Unreviewed archive SHA-256: {digest}; review snippets before execution")
    with ZipFile(io.BytesIO(payload)) as archive:
        manifest_path = ARCHIVE_ROOT + "MANIFEST.sha256"
        checksums = {}
        for line in archive.read(manifest_path).decode("utf-8").splitlines():
            expected, relative_path = line.split(maxsplit=1)
            member = ARCHIVE_ROOT + relative_path
            if hashlib.sha256(archive.read(member)).hexdigest() != expected:
                raise ValueError(f"Manifest mismatch: {member}")
            checksums[member] = expected
        if set(checksums) != set(archive.namelist()) - {manifest_path}:
            raise ValueError("Manifest does not cover archive payload")
        return [json.loads(line) for line in archive.read(ARCHIVE_ROOT + "tasks.jsonl").splitlines()]


def split_prompt(prompt: str) -> tuple[str, str]:
    """Separate the question from either the fenced or unfenced source snippet."""
    if fenced := re.fullmatch(r"(.*?)\n\n```python\n(.*?)\n```(?:\n\n(.*))?", prompt, re.DOTALL):
        question, code, suffix = fenced.groups()
        if suffix:
            question += "\n\n" + suffix
        return question, code
    return tuple(prompt.split("\n\n", 1))


def apply_child_limits() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_snippet(code: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="py-bug-trace-") as cwd:
        start = perf_counter_ns()
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-X", "utf8", "-c", code],
                cwd=cwd,
                env={},
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
                timeout=TIMEOUT_SECONDS,
                preexec_fn=apply_child_limits,
            )
            stdout, stderr = result.stdout, result.stderr
            returncode, timed_out = result.returncode, False
        except subprocess.TimeoutExpired as error:
            stdout, stderr = error.stdout or b"", error.stderr or b""
            returncode, timed_out = None, True
        elapsed_ns = perf_counter_ns() - start
    return {
        "runtime_ns": elapsed_ns,
        "stdout": stdout.decode("utf-8"),
        "stderr": stderr.decode("utf-8"),
        "returncode": returncode,
        "timed_out": timed_out,
    }


def audit_row(row: dict, runs: int, python_version: str) -> tuple[dict, list[dict]]:
    task_id = row["id"]
    question, code = split_prompt(row["prompt"])
    target_mode = "first_line" if "first line printed" in question.lower() else "full_stdout"
    original_label = row["answer"]
    evidence = []
    for run in range(1, runs + 1):
        result = run_snippet(code)
        observed = requested_output(result["stdout"], target_mode)
        evidence.append(
            {
                "id": task_id,
                "run": run,
                **result,
                "requested_output": observed,
                "matches_original_label": result["returncode"] == 0 and observed == original_label,
            }
        )
    consistent = (
        all(result["returncode"] == 0 for result in evidence)
        and len({result["requested_output"] for result in evidence}) == 1
    )
    reason = REVIEWED_EXCLUSIONS.get(task_id)
    if reason is None and not consistent:
        reason = "Execution failed or requested output varied across runs."
    provenance = f"py_bug_trace_dataset.zip (sha256:{ARCHIVE_SHA256})/{ARCHIVE_ROOT}tasks.jsonl#{task_id}"
    if task_id in SOURCE_ASSUMPTIONS:
        provenance += f" — {SOURCE_ASSUMPTIONS[task_id]}"
    return {
        "id": task_id,
        "family": task_id,
        "source": "py_bug_trace",
        "level": row["level"],
        "question": question,
        "code": code,
        "target_mode": target_mode,
        "answer": evidence[0]["requested_output"] if reason is None else "",
        "original_label": original_label,
        "runs": runs,
        "outputs_consistent": consistent,
        "status": "kept" if reason is None else "excluded",
        "exclusion_reason": reason,
        "python_version": python_version,
        "provenance": provenance,
        "license": None,
    }, evidence


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        parser.error("CPython 3.12 is required")
    if args.runs < 3:
        parser.error("At least three runs per snippet are required")
    python_version = subprocess.check_output([sys.executable, "-VV"], text=True).removesuffix("\n")
    rows = load_source(args.archive)
    records, evidence = [], []
    for row in rows:
        if row["level"] in (1, 2):
            record, results = audit_row(row, args.runs, python_version)
            records.append(record)
            evidence.extend(results)
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("Duplicate source task ID")

    save_jsonl(args.output_dir / "audited_source.jsonl", records)
    save_jsonl(args.output_dir / "run_results.jsonl", evidence)
    kept = sum(record["status"] == "kept" for record in records)
    logger.info("%s", python_version)
    logger.info(
        "Manifest verified; %d rows, %d executions, %d kept, %d excluded",
        len(records),
        len(evidence),
        kept,
        len(records) - kept,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
