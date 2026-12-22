"""Small-world exhaustive checks for the 130th study.

States are candidate matrices over k types and k named tracks.  The prior is the
identity bijection.  A state's distance is the number of candidate bits that
differ from the prior.  Queries are all reservation masks and nonempty
multiplicity vectors in {0,1,2}^k.
"""
from itertools import combinations, product
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from model130 import response, repair, source, permutation_rows


def matrices(k):
    return list(product(range(1 << k), repeat=k))


def distance(prior, rows):
    return sum((a ^ b).bit_count() for a, b in zip(prior, rows))


def states(k, dmax):
    """All matrices within dmax bit flips of the identity candidate graph."""
    prior = permutation_rows(k)
    ones = [(i, prior[i].bit_length() - 1) for i in range(k)]
    zeros = [(i, t) for i in range(k) for t in range(k) if not prior[i] >> t & 1]
    edges = ones + zeros
    out = [prior]
    if dmax >= 1:
        for i, t in edges:
            rows = list(prior)
            rows[i] ^= 1 << t
            out.append(tuple(rows))
    if dmax >= 2:
        for (i, t), (j, u) in combinations(edges, 2):
            rows = list(prior)
            rows[i] ^= 1 << t
            rows[j] ^= 1 << u
            out.append(tuple(rows))
    return out


def queries(k):
    out = []
    for r in range(1 << k):
        for pattern in product(range(3), repeat=k):
            items = tuple(i for i, u in enumerate(pattern) for _ in range(u))
            if items:
                out.append((r, items))
    return out


def replacement(prior, rows):
    diff = [i for i in range(len(prior)) if prior[i] != rows[i]]
    if len(diff) != 1:
        return None
    i = diff[0]
    if prior[i].bit_count() == 1 and rows[i].bit_count() == 1:
        return i, rows[i].bit_length() - 1
    return None


def repair_check(k):
    prior = permutation_rows(k)
    st1 = states(k, 1)
    st2 = [r for r in states(k, 2) if replacement(prior, r) is not None]
    one = []
    for rows in st1:
        got, claim, log = repair(prior, k, source(rows), extended=False)
        assert got == rows and log.expense()["frames"] == 2
        one.append(log.expense())
    ext = []
    rep_frames = set()
    for rows in st1 + st2:
        got, claim, log = repair(prior, k, source(rows), extended=True)
        assert got == rows and log.expense()["frames"] <= 3
        ext.append(log.expense())
        if rows in st2:
            rep_frames.add(log.expense()["frames"])
    return dict(k=k, checked=len(st1) + len(st2), one=[len(st1), len(st2)],
                core_frames=sorted({c["frames"] for c in one}),
                core_items=sorted({c["observations"] for c in one}),
                extended_frames=sorted({c["frames"] for c in ext}),
                extended_items=sorted({c["observations"] for c in ext}),
                replacement_frames=sorted(rep_frames))


def four_state(k):
    """The four states left after a first-frame pair {a, c}: adds and replacements."""
    prior = permutation_rows(k)
    four = []
    for i, t in ((0, 2), (2, 0)):
        rows = list(prior)
        rows[i] = prior[i] | (1 << t)
        four.append(tuple(rows))
        rows = list(prior)
        rows[i] = 1 << t
        four.append(tuple(rows))
    best = 0
    full = 0
    total = 0
    for q in queries(k):
        n = len({response(rows, *q) for rows in four})
        best = max(best, n)
        full += int(n == 4)
        total += 1
    return dict(k=k, states=4, queries=total, best_classes=best, separable=full)


def one_frame(k, dmax=1):
    st = states(k, dmax)
    best = 0
    total = 0
    for r, items in queries(k):
        vals = {response(rows, r, items) for rows in st}
        best = max(best, len(vals))
        total += 1
    return dict(k=k, dmax=dmax, states=len(st), queries=total, best_classes=best,
                separable=best == len(st))


def depth_two_possible(k, st, qs):
    sigs = [tuple(response(rows, r, items) for rows in st) for r, items in qs]
    for i, sig in enumerate(sigs):
        if len(set(sig)) == len(st):
            return True
        groups = {}
        for s, v in enumerate(sig):
            groups.setdefault(v, []).append(s)
        ok = True
        for g in groups.values():
            if len(g) == 1:
                continue
            if not any(len({s[j] for j in g}) == len(g) for s in sigs):
                ok = False
                break
        if ok:
            return True
    return False


def fixed_min(k, st, qs, limit=4):
    pairs = [(i, j) for i in range(len(st)) for j in range(i + 1, len(st))]
    full = (1 << len(pairs)) - 1
    masks = set()
    for r, items in qs:
        vals = [response(rows, r, items) for rows in st]
        m = 0
        for p, (i, j) in enumerate(pairs):
            if vals[i] != vals[j]:
                m |= 1 << p
        masks.add(m)
    masks = sorted(masks, key=lambda x: -x.bit_count())
    # greedy upper bound
    covered = 0
    used = []
    while covered != full:
        nxt = max(masks, key=lambda m: (m & ~covered).bit_count())
        used.append(nxt)
        covered |= nxt
    upper = len(used)
    # exhaustive search for smaller sizes
    def can(limit):
        def dfs(start, chosen, covered, left):
            if covered == full:
                return True
            if left == 0:
                return False
            # choose an uncovered pair with the fewest covering masks after start
            uncovered = full & ~covered
            p = (uncovered & -uncovered).bit_length() - 1
            cand = [m for m in masks if m >> p & 1]
            for m in cand:
                if dfs(0, chosen + [m], covered | m, left - 1):
                    return True
            return False
        return dfs(0, [], 0, limit)
    best = upper
    for size in range(1, upper):
        if can(size):
            best = size
            break
    return dict(k=k, states=len(st), pairs=len(pairs), minimum=best, greedy=upper)


def no_reservation(k):
    qs = [(0, items) for r, items in queries(k) if r == 0]
    st = states(k, 2)
    groups = {}
    for rows in st:
        groups.setdefault(tuple(response(rows, r, items) for r, items in qs), []).append(rows)
    merged = [g for g in groups.values() if len(g) > 1]
    return dict(k=k, states=len(st), queries=len(qs), classes=len(groups),
                merged_groups=len(merged), largest=max(map(len, groups.values())),
                example=[[int(x) for x in rows] for rows in merged[0][:3]] if merged else [])


def f1_groups(k, dmax):
    """Group states by the reading of the all-types single-copy frame."""
    st = states(k, dmax)
    q = (0, tuple(range(k)))
    groups = {}
    rows_reading = {}
    for rows in st:
        sig = response(rows, *q)
        groups.setdefault(sig, []).append(rows)
    sizes = sorted((len(g) for g in groups.values()), reverse=True)
    return dict(k=k, dmax=dmax, states=len(st), groups=len(groups), sizes=sizes)


def run():
    out = {}
    out["repair"] = [repair_check(k) for k in (2, 3, 4, 5, 6)]
    out["one_frame"] = [one_frame(k) for k in (2, 3, 4, 6)]
    out["four"] = [four_state(k) for k in (3, 4, 6)]
    out["adaptive"] = {}
    for k in (2, 3, 4, 6):
        st = states(k, 1)
        qs = queries(k)
        out["adaptive"][str(k)] = dict(states=len(st), one=one_frame(k)["separable"],
                                       two=depth_two_possible(k, st, qs))
    for k in (2, 3, 4):
        prior = permutation_rows(k)
        st2 = states(k, 1) + [r for r in states(k, 2) if replacement(prior, r) is not None]
        out["adaptive"][str(k) + "+rep"] = dict(states=len(st2),
                                                two=depth_two_possible(k, st2, queries(k)))
    out["f1"] = [f1_groups(k, d) for k in (2, 3, 6) for d in (1, 2)]
    out["fixed"] = [fixed_min(k, states(k, 1), queries(k)) for k in (2, 3)]
    out["no_reservation"] = [no_reservation(k) for k in (2, 3)]
    return out
