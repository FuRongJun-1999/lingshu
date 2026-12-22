"""Independent, read-only checks on the scope of chapters 133 and 147–150.

Run with Python 3.12+. Uses only the standard library and the chapter 149
orbit list. Does not import the archived solvers or require saved plans.
"""

import json
from collections import Counter
from functools import cache
from itertools import permutations, product
from pathlib import Path


def queries(k, *, full=False, extra=()):
    masks = range(1 << k)
    patterns = product(range(3), repeat=k)
    if not full:
        masks = [r for r in masks if r.bit_count() in (0, 1, k - 1)]
        # All once/twice, one type alone, or one type unlike the others.
        patterns = [
            p
            for p in patterns
            if (
                p.count(0) == k - 1
                or (0 not in p and max(p.count(1), p.count(2)) >= k - 1)
            )
            or (extra and sorted(p, reverse=True) == list(extra))
        ]
    active = [tuple((i, n) for i, n in enumerate(p) if n) for p in patterns if any(p)]
    return list(product(masks, active))


def answer(rows, reserve, active):
    # Copies of a type always have the same answer. Retain one bit per
    # present type, but count *every* copy when finding contested tracks.
    used = contested = bits = 0
    for i, copies in active:
        opened = rows[i] & ~reserve
        contested |= opened if copies == 2 else (opened & used)
        used |= opened
    for i, _ in active:
        opened = rows[i] & ~reserve
        if opened.bit_count() <= 1 and not (opened & contested):
            bits |= 1 << i
    return bits


def depth(prior, frames, limit=4):
    """Find the least worst-case depth up to the limit. None means no such tree."""
    k = len(prior)
    states = [prior]
    for i, j in product(range(k), repeat=2):
        changed = list(prior)
        changed[i] ^= 1 << j
        states.append(tuple(changed))
    partitions = set()
    for reserve, active in frames:
        blocks = {}
        for ix, state in enumerate(states):
            code = answer(state, reserve, active)
            blocks[code] = blocks.get(code, 0) | (1 << ix)
        if len(blocks) > 1:
            partitions.add(tuple(sorted(blocks.values())))
    # Try balanced queries first. Never discard a split based on a heuristic.
    choices = [sorted(p, key=int.bit_count, reverse=True) for p in partitions]
    choices.sort(key=lambda p: p[0].bit_count())

    @cache
    def fits(pool, remaining):
        if pool.bit_count() <= 1:
            return True
        if not remaining:
            return False
        if remaining == 1:
            # One query must put each state into its own answer block.
            size = pool.bit_count()
            return any(
                len(p) >= size and all((b & pool).bit_count() <= 1 for b in p)
                for p in choices
            )
        for partition in choices:
            for block in partition:
                part = block & pool
                if part == pool or not fits(part, remaining - 1):
                    break
            else:
                return True
        return False

    pool = (1 << len(states)) - 1
    result = next((d for d in range(1, limit + 1) if fits(pool, d)), None)
    fits.cache_clear()
    return result


def check_ball(k, full, expected, exceptions):
    frames = queries(k, full=full)
    expected_size = (1 << k) * (3**k - 1) if full else (2 * k + 1) * (2 + 4 * k)
    if len(frames) != expected_size:
        raise AssertionError(("query count", len(frames)))
    hist = Counter()
    found = []
    for prior in product(range(1 << k), repeat=k):
        if sum((m ^ (1 << i)).bit_count() for i, m in enumerate(prior)) > 2:
            continue
        d = depth(prior, frames)
        hist[d] += 1
        if (d == 2) != all(m.bit_count() <= 1 for m in prior):
            found.append(prior)
    if hist != expected or found != exceptions:
        raise AssertionError((k, full, hist, found))
    print(
        f"k={k} ball(2) {'full' if full else 'menu'}: {dict(hist)}, exceptions={found}"
    )


def orbit(rows):
    for p in permutations(range(4)):
        yield tuple(
            sum(((rows[i] >> j) & 1) << bit for bit, j in enumerate(p)) for i in p
        )


def check_menu():
    path = Path(__file__).parent / "149_复算/orbits.json"
    rows = json.loads(path.read_bytes())["items"]
    menu = queries(4)
    extra_a = queries(4, extra=(2, 1, 1, 0))
    extra_b = queries(4, extra=(2, 2, 1, 0))
    seen = set()
    counts = Counter()
    shared = 0
    combined = sorted(set(extra_a) | set(extra_b))
    recovered_a = recovered_b = recovered_joint = 0
    if (len(menu), len(extra_a), len(extra_b), len(combined)) != (162, 270, 270, 378):
        raise AssertionError("unexpected menu sizes")
    for row in rows:
        prior = tuple(row["rows"])
        if len(prior) != 4 or not all(type(m) is int and 0 <= m < 16 for m in prior):
            raise AssertionError(("invalid prior", prior))
        group = set(orbit(prior))
        if (
            min(group) != prior
            or len(group) != row["size"]
            or not seen.isdisjoint(group)
        ):
            raise AssertionError(("orbit", prior))
        seen.update(group)
        d = depth(prior, menu)
        if d is None or d != row["depth_menu"]:
            raise AssertionError(("menu", prior, d, row["depth_menu"]))
        counts[d] += 1
        if d == 4:
            # Rerun the joint menu rather than assuming independent effects.
            a = depth(prior, extra_a, 3) == 3
            b = depth(prior, extra_b, 3) == 3
            joint = depth(prior, combined, 3) == 3
            if joint != (a or b):
                raise AssertionError(("unexpected interaction", prior, a, b, joint))
            recovered_a += len(group) * a
            recovered_b += len(group) * b
            shared += len(group) * (a and b)
            recovered_joint += len(group) * joint
    if len(seen) != 65536 or counts != {2: 19, 3: 363, 4: 2662}:
        raise AssertionError((len(seen), counts))
    totals = (recovered_a, recovered_b, shared, recovered_joint)
    if totals != (8340, 7188, 7044, 8484):
        raise AssertionError(("recoveries", totals))
    print(f"k=4 menu: {len(rows)} orbits, {len(seen)} priors, depths={dict(counts)}")
    print(f"4 to 3 frames (+2110, +2210, shared, joint): {totals}")


if __name__ == "__main__":
    counterexamples = [(0, 2, 5), (0, 3, 4), (1, 0, 6), (1, 6, 0), (3, 0, 4), (5, 2, 0)]
    for full in (True, False):
        check_ball(3, full, {2: 19, 3: 27}, counterexamples)
    check_ball(4, True, {2: 23, 3: 114}, [])
    check_menu()
