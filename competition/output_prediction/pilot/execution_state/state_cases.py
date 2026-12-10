"""Original paired execution-state exercises for the matched Halo experiment."""

from textwrap import dedent

# Pair members use different program structure to expose the same decision.
# Watch only frame inputs needed to interpret the observed return or yield.
CASES = (
    (
        "terminal-select",
        "recursion",
        {"shelf": ("width",)},
        """
        def shelf(width):
            if width == 0:
                print("flush")
                return 7
            if width < 0:
                print("overhang")
                return 3
            return shelf(width - 2)

        print(shelf(4), shelf(3))
    """,
    ),
    (
        "terminal-select",
        "recursion",
        {"find": ("slot",)},
        """
        def find(tiles, slot):
            if slot >= len(tiles):
                return "edge"
            tile = tiles[slot]
            if tile == "#":
                print(slot)
                return "wall"
            return find(tiles, slot + 1)

        for rack in ("ab#", "cd"):
            print(find(rack, 0))
    """,
    ),
    (
        "terminal-effect",
        "recursion",
        {"total": ("count", "saved")},
        """
        def total(count, saved):
            saved += count
            print("seen", saved)
            if count == 1:
                return saved
            return total(count - 2, saved)

        print("sum", total(5, 0))
    """,
    ),
    (
        "terminal-effect",
        "recursion",
        {"gap": ("text",)},
        """
        def gap(text):
            try:
                if not text or text[-1] == ".":
                    return len(text)
                return gap(text[:-1])
            finally:
                print(text or "empty")

        print("left", gap("a.bc"))
    """,
    ),
    (
        "unwind-combine",
        "recursion",
        {"fees": ("units", "fee")},
        """
        def fees(units):
            if not units:
                return 2
            fee = 2 if units % 2 else 5
            partial = fees(units - 1)
            return fee + partial

        print(fees(3))
    """,
    ),
    (
        "unwind-combine",
        "recursion",
        {"bracket": ("text", "tag")},
        """
        def bracket(text):
            if len(text) == 1:
                return text.upper()
            tag = text[-1]
            return tag + bracket(text[:-1]) + tag

        print(bracket("kmp"))
    """,
    ),
    (
        "relay-or-replace",
        "recursion",
        {"clip": ("point", "child")},
        """
        def clip(point):
            if point <= 0:
                print("floor", point)
                return 2
            child = clip(point - 3)
            if child < point:
                child = point - 1
            return child

        print("height", clip(7))
    """,
    ),
    (
        "relay-or-replace",
        "recursion",
        {"quote": ("layer", "answer")},
        """
        def quote(layer):
            if layer == 0:
                return 5
            answer = quote(layer - 1)
            if layer == 2:
                return answer * 2
            print(layer, answer)
            return answer

        print(quote(3))
    """,
    ),
    (
        "shared-exhaustion",
        "iterator",
        {"codes": ("piece",)},
        """
        def codes():
            for piece in ("uv", "q", "rst"):
                yield piece[-1]
            print("closed")

        items = codes()
        print(next(items))
        print("".join(items))
        print(next(items, "-"))
    """,
    ),
    (
        "shared-exhaustion",
        "iterator",
        {"pulse": ("count",)},
        """
        def pulse():
            count = 3
            while count:
                yield count * count
                count -= 1

        service = pulse()
        linked = service
        print(list(zip(range(2), service)))
        print(list(linked), list(service))
    """,
    ),
    (
        "boundary-consumption",
        "iterator",
        {"rates": ("number",)},
        """
        def rates():
            for number in (4, 5, 9, 2):
                yield number

        stream = rates()
        hit = any(value % 3 == 0 for value in stream)
        print(hit)
        print(tuple(stream))
    """,
    ),
    (
        "boundary-consumption",
        "iterator",
        {"letters": ("char",)},
        """
        def letters():
            for char in "llrts":
                yield char

        rest = letters()
        used = []
        for char in rest:
            if char != "l":
                break
            used.append(char)
        print("".join(used))
        print(next(rest), next(rest), next(rest, "end"))
    """,
    ),
    (
        "delegated-stop",
        "iterator",
        {"leaf": (), "parts": ("fee",)},
        """
        def leaf():
            yield 4
            return 9

        def parts():
            fee = yield from leaf()
            print("fees", fee)
            yield fee - 1

        print(list(parts()))
    """,
    ),
    (
        "delegated-stop",
        "iterator",
        {"meter": ("amount", "charge")},
        """
        def meter(amount):
            charge = yield amount
            print("charge", charge)
            return charge + 1

        counter = meter(6)
        print(next(counter))
        try:
            counter.send(4)
        except StopIteration as stop:
            print("total", stop.value)
        print(next(counter, "off"))
    """,
    ),
    (
        "shared-recursive-pull",
        "recursion",
        {"supply": ("mark",), "read": ("mark", "rest")},
        """
        def supply():
            for mark in (2, 5, 0, 8):
                yield mark

        def read(source):
            mark = next(source)
            if not mark:
                return 1
            rest = read(source)
            print(mark, rest)
            return mark + rest

        stream = supply()
        print("total", read(stream), "left", next(stream, "none"))
        print(next(stream, "end"))
    """,
    ),
)


def candidates():
    """Yield stable IDs and canonical source strings for the 15 exercises."""
    for index, (pair, skill, watch, code) in enumerate(CASES, start=1):
        yield {
            "id": f"v048-state-{index:02}",
            "family": f"state-supervision-{pair}",
            "pair": pair,
            "skill": skill,
            "watch": watch,
            "code": dedent(code).strip(),
        }
