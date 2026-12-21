"""Candidate-matrix model for the 130th study: local repair of a known one-to-one graph.

A candidate matrix M has one row per anonymous measurement type and one bit per
named old track.  A frame is a reservation mask (tracks hidden from anonymous
measurements) plus an item list (type indices, possibly repeated).  A present
item is ACCEPTed iff its open candidate set is empty, or is a singleton whose
track is claimed by no other present copy.
"""
from functools import cache
from itertools import combinations


class Request:
    """Recorded oracle.  The first argument is the open-track mask (as in 129)."""
    def __init__(self, callback, k, n, b):
        self.call = callback
        self.all = (1 << k) - 1
        self.k = k
        self.n = n
        self.b = b
        self.trace = []
        self.memo = {}

    def query(self, open_mask, items):
        items = tuple(items)
        reserve = self.all ^ open_mask
        assert 0 <= open_mask <= self.all and reserve.bit_count() <= self.b
        assert items and all(0 <= i < self.n for i in items)
        if (reserve, items) not in self.memo:
            ans = tuple(self.call(reserve, items))
            assert len(items) == len(ans) and set(ans) <= {0, 1}
            self.trace.append([reserve, items, ans])
            self.memo[reserve, items] = ans
        return self.memo[reserve, items]

    def expense(self):
        return dict(frames=len(self.trace),
                    observations=sum(len(q) for r, q, y in self.trace),
                    explicit=sum(r.bit_count() for r, q, y in self.trace),
                    most=max([0] + [r.bit_count() for r, q, y in self.trace]))


def response(rows, reserved, items):
    """Accept bits of a frame under candidate rows (tuple of bitmasks)."""
    eff = [rows[i] & ~reserved for i in items]
    claims = {}
    for m in eff:
        x = m
        while x:
            b = x & -x
            t = b.bit_length() - 1
            claims[t] = claims.get(t, 0) + 1
            x -= b
    out = []
    for j, m in enumerate(eff):
        if m == 0:
            out.append(1)
        elif m.bit_count() == 1:
            out.append(int(claims[m.bit_length() - 1] == 1))
        else:
            out.append(0)
    return tuple(out)


def source(rows):
    """Oracle over a fixed candidate matrix."""
    rows = tuple(rows)
    def invoke(reserved, items):
        return response(rows, reserved, items)
    return invoke


def permutation_rows(k, order=None):
    """One candidate per type; order[i] is the track of type i."""
    order = list(range(k)) if order is None else list(order)
    assert sorted(order) == list(range(k))
    return tuple(1 << order[i] for i in range(k))


def only(mask):
    assert mask and mask.bit_count() == 1
    return mask.bit_length() - 1


def prior_rows(k, pi):
    """pi[i] = track index matched by type i (a bijection)."""
    return tuple(1 << pi[i] for i in range(k))


def repair(prior, k, call, extended=False):
    """Local repair from a known one-to-one graph.

    Promise: the actual matrix differs from prior by at most one candidate bit
    (three families: none / one added edge / one deleted edge).  With
    extended=True the promise also admits one replacement in one row
    (two bits in the same row).  Returns (rows, claim, log).
    """
    n = len(prior)
    allm = (1 << k) - 1
    log = Request(call, k, n, k - 1)
    rows = list(prior)
    bits = log.query(allm, tuple(range(n)))
    D = [i for i, b in enumerate(bits) if not b]
    if not D:
        twice = log.query(allm, tuple(i for i in range(n) for _ in (0, 1)))
        assert all(twice[2 * i] == twice[2 * i + 1] for i in range(n))
        acc = [i for i in range(n) if twice[2 * i]]
        if not acc:
            return tuple(rows), ("none",), log
        if len(acc) != 1:
            return None, ("outside", tuple(("double_accept", tuple(acc)))), log
        a = acc[0]
        rows[a] = 0
        return tuple(rows), ("delete", a, only(prior[a])), log
    if len(D) != 2:
        return None, ("outside", tuple(D)), log
    a, c = D
    ta, tc = only(prior[a]), only(prior[c])
    alone = log.query(allm, (a,))[0]
    if alone == 0:
        rows[a] = prior[a] | (1 << tc)
        return tuple(rows), ("add", a, tc), log
    if not extended:
        rows[c] = prior[c] | (1 << ta)
        return tuple(rows), ("add", c, ta), log
    probe = log.query(1 << tc, (a, a, c, c))
    left, right = probe[:2], probe[2:]
    if left == (0, 0) and right == (0, 0):
        rows[a] = 1 << tc
        return tuple(rows), ("replace", a, tc), log
    if left == (1, 1) and right == (0, 0):
        rows[c] = prior[c] | (1 << ta)
        return tuple(rows), ("add", c, ta), log
    assert left == (1, 1) and right == (1, 1)
    rows[c] = 1 << ta
    return tuple(rows), ("replace", c, ta), log
