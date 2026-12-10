"""Freeze exact stdout and selected CPython execution events for the training pair."""

import argparse
import builtins
import dis
import json
import resource
import subprocess
import sys
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from competition.output_prediction.halo_sft.convert import read_jsonl, write_jsonl
from competition.output_prediction.pilot.labeler import (
    label_candidate,
    require_python_version,
)
from competition.output_prediction.splits.freeze_splits import (
    get_sha256,
    verify_isolation,
)

from .state_cases import candidates

ROOT = Path(__file__).resolve().parents[4]
SOURCE = "<state-supervision>"
TRACE_SEEDS = (17, 29, 43, 59, 73)


def trace_execution(code, watch):
    """Return separately captured stdout and events for the designated frames."""
    events = []
    stdout = StringIO()
    pulls = {}

    def show(*args, **kwargs):
        frame = sys._getframe(1)
        if frame.f_code.co_name in watch and frame.f_code.co_filename == SOURCE:
            events.append(f"{frame.f_code.co_name}@{frame.f_lineno} emits")
        builtins.print(*args, **kwargs, file=stdout)

    def trace(frame, event, value):
        name = frame.f_code.co_name
        if frame.f_code.co_filename != SOURCE or name not in watch:
            return None
        if event == "return":
            opcode = dis.opname[frame.f_code.co_code[frame.f_lasti]]
            state = ", ".join(f"{key}={frame.f_locals[key]!r}" for key in watch[name] if key in frame.f_locals)
            if opcode == "YIELD_VALUE":
                consumer = frame.f_back.f_lineno
                count = pulls.get(frame, 0) + 1
                pulls[frame] = count
                events.append(f"{name}({state}) yields item {count}: {value!r} to line {consumer}")
            elif opcode in {"RETURN_CONST", "RETURN_VALUE"}:
                if frame in pulls:
                    count = pulls.pop(frame)
                    events.append(f"{name}({state}) stops after {count} items; returns {value!r}")
                else:
                    events.append(f"{name}({state}) at line {frame.f_lineno} returns {value!r}")
            else:
                raise ValueError(f"Unexpected exit from {name}: {opcode}")
        return trace

    sys.settrace(trace)
    try:
        exec(compile(code, SOURCE, "exec"), {"__name__": "__main__", "print": show})  # noqa: S102
    finally:
        sys.settrace(None)
    if not events or len(events) > 24:
        raise ValueError("Expected a bounded execution trace")
    return stdout.getvalue(), "\n".join(events)


def read_trace(row):
    """Replay the instrumented program in fresh, resource-limited subprocesses."""
    payload = json.dumps({key: row[key] for key in ("code", "watch")}).encode()
    responses = []
    with TemporaryDirectory(prefix="halo-state-label-") as directory:
        for seed in TRACE_SEEDS:
            response = subprocess.run(
                [sys.executable, "-m", __spec__.name, "--trace-worker"],
                input=payload,
                capture_output=True,
                check=True,
                timeout=5,
                cwd=directory,
                env={"PYTHONHASHSEED": str(seed), "PYTHONPATH": str(ROOT), "LC_ALL": "C.UTF-8"},
            )
            if response.stderr:
                raise ValueError(f"{row['id']}: unexpected instrumentation stderr")
            responses.append(response.stdout)
    if len(set(responses)) != 1:
        raise ValueError(f"{row['id']}: trace depends on hash seed")
    return json.loads(responses[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-worker", action="store_true")
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trace_worker:
        compilation = json.load(sys.stdin)
        resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
        if sys.platform.startswith("linux"):
            resource.setrlimit(resource.RLIMIT_AS, (128 * 1024 * 1024, 128 * 1024 * 1024))
        json.dump(trace_execution(**compilation), sys.stdout)
        return
    if not args.anchors or not args.output:
        parser.error("--anchors and --output are required")
    version = require_python_version()
    anchors = read_jsonl(args.anchors)
    if len(anchors) != 15:
        raise ValueError("Expected 15 byte-identical v0.4.1 anchors")
    records, traces = [], []
    for case in candidates():
        original = {
            **case,
            "question": "What does the following Python code print?",
            "target_mode": "full_stdout",
        }
        row = label_candidate(original, seed=42, python_version=version)
        stdout, trace = read_trace(case)
        if row["status"] != "kept" or not stdout.endswith("\n") or stdout[:-1] != row["answer"]:
            raise ValueError(f"{row['id']}: pinned original and instrumented stdout disagree")
        row["source"] = "original-authored"
        source = Path(__file__).with_name("state_cases.py")
        row["provenance"] = f"state_cases.py sha256:{get_sha256(source)}"
        records.append(row)
        traces.append(
            {
                "id": row["id"],
                "pair": case["pair"],
                "skill": case["skill"],
                "stdout": stdout,
                "trace": trace,
                "hash_seeds": TRACE_SEEDS,
            }
        )
    verify_isolation({"anchors": anchors, "drills": records})
    args.output.mkdir(parents=True, exist_ok=False)
    additions = args.output / "drills.jsonl"
    write_jsonl(records, additions)
    (args.output / "train.jsonl").write_bytes(args.anchors.read_bytes() + additions.read_bytes())
    write_jsonl(traces, args.output / "traces.jsonl")
    print(  # noqa: T201 - CLI result
        json.dumps(
            {
                "python": version,
                "rows": len(anchors) + len(records),
                "answer_checks_per_drill": 5,
                "trace_checks_per_drill": len(TRACE_SEEDS),
                "anchor_sha256": get_sha256(args.anchors),
                **{str(path.name): get_sha256(path) for path in sorted(args.output.iterdir())},
            }
        )
    )


if __name__ == "__main__":
    main()
