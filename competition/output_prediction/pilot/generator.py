"""Build deterministic Python output-prediction candidates."""

import argparse
import hashlib
import json
import random
import sys
from textwrap import dedent

GENERATOR_VERSION = "1"
DEFAULT_SEED = 1729
DEFAULT_N = 24
PARAMETERS = range(2, 1_000_002)

TEMPLATES = (
    (
        "generator_send",
        "full_stdout",
        """
        def counter(start):
            while True:
                increment = yield start
                start += increment

        stream = counter({value})
        print(next(stream))
        print(stream.send(3))
        print(stream.send(-1))
        """,
    ),
    (
        "generator_delegated_return",
        "first_line",
        """
        def inner(value):
            yield value * 2
            return value + 1

        def outer(value):
            result = yield from inner(value)
            yield result * 3

        first, second = outer({value})
        print(second - first)
        print(first)
        """,
    ),
    (
        "generator_throw_recovery",
        "full_stdout",
        """
        def recover(value):
            try:
                yield value
            except LookupError:
                yield value + 10
            yield value - 1

        stream = recover({value})
        print(next(stream))
        print(stream.throw(KeyError("missing")))
        print(next(stream))
        """,
    ),
    (
        "asyncio_event_handshake",
        "full_stdout",
        """
        import asyncio

        async def worker(ready, release):
            print("ready", {value})
            ready.set()
            await release.wait()
            print("released", {value} + 1)

        async def main():
            ready, release = asyncio.Event(), asyncio.Event()
            task = asyncio.create_task(worker(ready, release))
            await ready.wait()
            print("acknowledged")
            release.set()
            await task

        asyncio.run(main())
        """,
    ),
    (
        "asyncio_queue_fifo",
        "first_line",
        """
        import asyncio

        async def main():
            queue = asyncio.Queue()
            await queue.put({value})
            await queue.put({value} + 5)
            first = await queue.get()
            await queue.put(first * 2)
            print(await queue.get())
            print(await queue.get())

        asyncio.run(main())
        """,
    ),
    (
        "asyncio_iterator_filter",
        "full_stdout",
        """
        import asyncio

        async def values(start):
            for step in (0, 1, 4):
                yield start + step

        async def main():
            result = [value - {value} async for value in values({value}) if value % 2 == 0]
            print(result)
            print(sum(result) + {value})

        asyncio.run(main())
        """,
    ),
    (
        "list_slice_alias",
        "full_stdout",
        """
        values = [{value}, {value} + 1, {value} + 2, {value} + 3]
        alias = values
        copy = values[::2]
        values[1:3] = [0]
        print(alias)
        print(copy)
        """,
    ),
    (
        "starred_unpacking",
        "full_stdout",
        """
        first, *middle, last = range({value}, {value} + 5)
        middle.reverse()
        print(first + last)
        print(*middle, sep=":")
        """,
    ),
)

QUESTIONS = {
    "full_stdout": (
        "What is the exact stdout of this Python code? Omit one final LF if present; keep all other spaces and line breaks."
    ),
    "first_line": "What is the first line printed by this Python code? Do not include the line break.",
}


def generate_candidates(seed: int, n: int) -> list[dict[str, str]]:
    """Render n distinct candidates, cycling through the template families."""
    values = random.Random(seed).sample(PARAMETERS, n)
    candidates = []
    for index, value in enumerate(values):
        family, target_mode, template = TEMPLATES[index % len(TEMPLATES)]
        code = dedent(template).lstrip("\n").format(value=value)
        content = f"{family}\0{target_mode}\0{code}".encode()
        candidate_id = f"pilot-{hashlib.sha256(content).hexdigest()[:20]}"
        candidates.append(
            {
                "id": candidate_id,
                "family": family,
                "question": QUESTIONS[target_mode],
                "code": code,
                "target_mode": target_mode,
            }
        )
    return candidates


def parse_generation_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="number of candidates")
    args = parser.parse_args()
    if not 1 <= args.n <= len(PARAMETERS):
        parser.error(f"--n must be between 1 and {len(PARAMETERS)}")
    return args


if __name__ == "__main__":
    args = parse_generation_args(__doc__)
    for row in generate_candidates(args.seed, args.n):
        sys.stdout.write(json.dumps(row) + "\n")
