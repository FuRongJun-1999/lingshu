# -*- coding: utf-8 -*-
"""Verification for chapter 148: exact depth-2 predicate on all k=3 priors and a k=4 counterexample sample."""
from pathlib import Path
import sys, time
from itertools import product
from collections import Counter

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path[:0] = [str(BASE), str(ROOT / "36_复算"), str(ROOT / "131_复算"), str(ROOT / "130_复算")]
from model130 import response, permutation_rows
from artifact import record, digest

K = 3

def neighbors(M, k=K):
    out = [tuple(M)]
    for i in range(k):
        for t in range(k):
            r = list(M)
            r[i] ^= 1 << t
            out.append(tuple(r))
    return out

def menu_masks(k):
    return [0] + [1 << t for t in range(k)] + [((1 << k) - 1) ^ (1 << t) for t in range(k)]

def menu_patterns(k):
    pats = [tuple([1] * k), tuple([2] * k)]
    for i in range(k):
        for a, b in ((2, 1), (1, 2), (1, 0), (2, 0), (2, 2)):
            p = [b] * k
            p[i] = a
            pats.append(tuple(p))
    return sorted(set(pats))

def qset(masks, pats):
    out = []
    for r in masks:
        for pat in pats:
            items = tuple(i for i, u in enumerate(pat) for _ in range(u))
            if items:
                out.append((r, items))
    return list(dict.fromkeys(out))

def partitions(M, k, qlist):
    S = neighbors(M, k)
    n = len(S)
    seen = {}
    for r, items in qlist:
        sg = tuple(response(rows, r, items) for rows in S)
        blocks = tuple(sorted(sum(1 << i for i, v in enumerate(sg) if v == g) for g in set(sg)))
        seen.setdefault(blocks, (r, items))
    return S, seen

def analyze(M, k, qlist):
    S, seen = partitions(M, k, qlist)
    n = len(S)
    plist = list(seen.keys())
    Q = len(plist)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    sep = {}
    for qi, blocks in enumerate(plist):
        for bi in range(len(blocks)):
            for bj in range(bi + 1, len(blocks)):
                x = blocks[bi]
                while x:
                    lb = x & -x
                    i = lb.bit_length() - 1
                    x -= lb
                    y = blocks[bj]
                    while y:
                        lb2 = y & -y
                        j = lb2.bit_length() - 1
                        y -= lb2
                        key = (i, j) if i < j else (j, i)
                        sep[key] = sep.get(key, 0) | (1 << qi)
    if any(sep.get(p, 0) == 0 for p in pairs):
        return dict(identifiable=False, collisions=sum(1 for p in pairs if sep.get(p, 0) == 0),
                    partitions=Q)
    full = (1 << Q) - 1

    def gmask(g):
        if len(g) <= 1:
            return full
        m = full
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                i, j = (g[a], g[b]) if g[a] < g[b] else (g[b], g[a])
                m &= sep[(i, j)]
                if not m:
                    return 0
        return m

    memo = {}

    def two_ok(g):
        if g.bit_count() <= 1:
            return True
        if g in memo:
            return memo[g]
        idxs = [i for i in range(n) if g >> i & 1]
        if gmask(idxs):
            memo[g] = True
            return True
        for blocks in plist:
            gs = [blk & g for blk in blocks]
            gs = [x for x in gs if x]
            if len(gs) == 1:
                continue
            if all(gmask([i for i in range(n) if h >> i & 1]) for h in gs):
                memo[g] = True
                return True
        memo[g] = False
        return False

    def root_ok(depth):
        for blocks in plist:
            gs = list(blocks)
            if len(gs) == 1:
                continue
            if depth == 2:
                if all(gmask([i for i in range(n) if h >> i & 1]) for h in gs):
                    return True
            else:
                if all(two_ok(h) for h in gs):
                    return True
        return False

    if any(len(blocks) == n for blocks in plist):
        return dict(identifiable=True, depth=1, partitions=Q)
    if root_ok(2):
        return dict(identifiable=True, depth=2, partitions=Q)
    if root_ok(3):
        return dict(identifiable=True, depth=3, partitions=Q)
    return dict(identifiable=True, depth=4, partitions=Q)

from small130 import queries, states
qs3 = queries(3)
def find_plan(M, k, qlist, maxdepth=4):
    S, seen = partitions(M, k, qlist)
    n = len(S)
    plist = list(seen.items())

    def build(sub, depth, memo):
        if sub.bit_count() <= 1:
            return None
        if depth == 0:
            return False
        key = (sub, depth)
        if key in memo:
            return memo[key]
        for blocks, q in plist:
            parts = []
            for blk in blocks:
                x = blk & sub
                if x:
                    parts.append(x)
            if len(parts) == 1:
                continue
            children = {}
            ok = True
            for part in parts:
                child = build(part, depth - 1, memo)
                if child is False:
                    ok = False
                    break
                if child is not None:
                    children[part] = child
            if ok:
                res = (q, children)
                memo[key] = res
                return res
        memo[key] = False
        return False

    for depth in range(1, maxdepth + 1):
        memo = {}
        tree = build((1 << n) - 1, depth, memo)
        if tree not in (False, None):
            return dict(qlist=qlist, states=S, tree=tree, depth=depth)
    return None


def run_plan(plan, truth):
    qlist = plan["qlist"]
    pool = list(plan["states"])
    trace = []

    def walk(node):
        nonlocal pool
        if node is None:
            return
        q, children = node
        r, items = q
        ans = tuple(response(truth, r, items))
        trace.append([r, list(items), list(ans)])
        newpool = []
        for st in pool:
            if response(st, r, items) == ans:
                newpool.append(st)
        pool = newpool
        if len(pool) == 1:
            return
        # pick child key whose block contains the surviving state(s)
        for bmask, child in children.items():
            if any(bmask >> idx & 1 for idx, st in enumerate(plan["states"]) if st in pool):
                walk(child)
                break

    walk(plan["tree"])
    assert len(pool) == 1, pool
    return pool[0], trace


def tree_ser(node):
    if node is None:
        return None
    q, children = node
    return {"q": [q[0], list(q[1])], "children": [[bm, tree_ser(ch)] for bm, ch in children.items()]}


def tree_frames(node):
    if node is None:
        return 0
    q, children = node
    return 1 + max([tree_frames(ch) for ch in children.values()] + [0])


def tree_nodes(node):
    if node is None:
        return 0
    q, children = node
    return 1 + sum(tree_nodes(ch) for ch in children.values())


def tree_leaves(node):
    if node is None:
        return 0
    q, children = node
    if not children:
        return 1
    return sum(tree_leaves(ch) for ch in children.values())



def row_sizes(M):
    return tuple(bin(x).count("1") for x in M)


def shape(M):
    sz = row_sizes(M)
    return (tuple(sorted(sz)), sum(1 for x in M if x == 0), sum(1 for x in sz if x > 1))


from small130 import queries, states
import json, itertools, random
from hashlib import sha256

P147 = "73fd8687bfe56405a49ac3a5ba6e623bdf10ea2782a48d759bcd9aee870773ad"


def deconly(M, k):
    return [[t for t in range(k) if x >> t & 1] for x in M]


def pred2(M, k):
    rows = deconly(M, k)
    multi = [r for r in rows if len(r) > 1]
    if len(multi) > 1:
        return False
    if len(multi) == 0:
        return True
    S = set(multi[0])
    others = [r for r in rows if len(r) == 1]
    if not others:
        return True
    cols = {r[0] for r in others}
    if len(cols) != 1:
        return False
    c = next(iter(cols))
    return (c not in S) or (len(S) == k)


def load_147():
    raw = (ROOT / "147_复算" / "priors.json").read_text(encoding="utf8")
    obj = json.loads(raw)
    canon_txt = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    assert sha256(canon_txt.encode("utf8")).hexdigest() == P147
    return obj


def run(write=False):
    t0 = time.time()
    obj = load_147()
    items = obj["items"]
    assert len(items) == 512 and obj["k"] == 3
    true_set = []
    pred_hist = {}
    for it in items:
        M = tuple(it["rows"])
        assert it["multi_rows"] == sum(1 for x in M if bin(x).count("1") > 1)
        p2 = pred2(M, 3)
        d2 = it["depth"]["full"] == 2
        assert p2 == d2, (M, it["depth"], p2)
        if p2:
            true_set.append(M)
        pred_hist[(it["multi_rows"], p2)] = pred_hist.get((it["multi_rows"], p2), 0) + 1
    assert len(true_set) == 130
    assert pred_hist == {(0, True): 64, (1, True): 66, (1, False): 126, (2, False): 192, (3, False): 64}, pred_hist
    # P false => full depth exactly 3
    for it in items:
        if not pred2(tuple(it["rows"]), 3):
            assert it["depth"]["full"] == 3, it["rows"]
    # shape table (shape = (sorted row sizes, #empty rows, #multi rows))
    sh = {}
    for it in items:
        M = tuple(it["rows"])
        key = (shape(M), pred2(M, 3))
        sh[key] = sh.get(key, 0) + 1
    assert sh == {
        (((0, 0, 0), 3, 0), True): 1, (((0, 0, 1), 2, 0), True): 9,
        (((0, 1, 1), 1, 0), True): 27, (((1, 1, 1), 0, 0), True): 27,
        (((0, 0, 2), 2, 1), True): 9, (((0, 0, 3), 2, 1), True): 3,
        (((0, 1, 2), 1, 1), True): 18, (((0, 1, 2), 1, 1), False): 36,
        (((0, 1, 3), 1, 1), True): 18, (((1, 1, 2), 0, 1), True): 9,
        (((1, 1, 2), 0, 1), False): 72, (((1, 1, 3), 0, 1), True): 9,
        (((1, 1, 3), 0, 1), False): 18, (((0, 2, 2), 1, 2), False): 27,
        (((0, 2, 3), 1, 2), False): 18, (((0, 3, 3), 1, 2), False): 3,
        (((1, 2, 2), 0, 2), False): 81, (((1, 2, 3), 0, 2), False): 54,
        (((1, 3, 3), 0, 2), False): 9, (((2, 2, 2), 0, 3), False): 27,
        (((2, 2, 3), 0, 3), False): 27, (((2, 3, 3), 0, 3), False): 9,
        (((3, 3, 3), 0, 3), False): 1}
    # query counts for all spaces used
    assert len(queries(3)) == 208
    assert len([q for q in queries(3) if q[0].bit_count() <= 1]) == 104
    assert len([q for q in queries(3) if q[0] == 0]) == 26
    assert len(qset(menu_masks(3), menu_patterns(3))) == 98
    assert len(qset([r for r in menu_masks(3) if r.bit_count() <= 1], menu_patterns(3))) == 56
    # depth-2 sets identical across full/one/menu/menu1
    for a in ("one", "menu", "menu1"):
        assert all((it["depth"][a] == 2) == (it["depth"]["full"] == 2) for it in items), a
    # none's 2-frame priors are a subset (24 of the 130)
    none2 = [it for it in items if it["depth"]["none"] == 2]
    assert len(none2) == 24 and all(pred2(tuple(it["rows"]), 3) for it in none2)
    # examples
    ex = {(0, 0, 3): True, (0, 1, 3): False, (0, 2, 5): True, (0, 1, 5): False,
          (0, 0, 7): True, (1, 1, 3): False, (0, 3, 3): False, (3, 3, 3): False,
          (7, 7, 7): False, (0, 0, 0): True, (1, 1, 7): True, (0, 1, 0): True}
    for M, want in ex.items():
        assert pred2(M, 3) == want, (M, pred2(M, 3), want)
    # k=4 sample under full queries(4)=1280
    full4 = queries(4)
    assert len(full4) == 1280
    vals = list(range(1 << 4))
    def rowset(x):
        return [t for t in range(4) if x >> t & 1]
    rows_le1 = [x for x in vals if len(rowset(x)) <= 1]
    rows_multi = [x for x in vals if len(rowset(x)) > 1]
    rng = random.Random(148)
    g1 = [tuple(r) for r in itertools.product(rows_le1, repeat=4)]
    m1 = []
    for mi in range(4):
        for m in rows_multi:
            for r in itertools.product(rows_le1, repeat=3):
                rows = list(r)
                rows.insert(mi, m)
                m1.append(tuple(rows))
    allp = [tuple(rows) for rows in itertools.product(vals, repeat=4)]
    multi2 = [M for M in allp if sum(1 for r in deconly(M, 4) if len(r) > 1) >= 2]
    assert (len(rows_le1), len(g1), len(m1), len(multi2)) == (5, 625, 5500, 59411), (len(rows_le1), len(g1), len(m1), len(multi2))
    g2 = rng.sample(m1, 250)
    g3 = rng.sample(multi2, 150)
    assert len(g1) + len(g2) + len(g3) == 1025
    groups = {"g1_rows_le1": g1, "g2_multi1": g2, "g3_multi2": g3}
    hist = {}
    ghist = {}
    mismatch = 0
    ge4 = []
    for gi, samp in groups.items():
        gh = {}
        for M in samp:
            r = analyze(M, 4, full4)
            d = r["depth"] if r["identifiable"] else "no"
            ok = pred2(M, 4)
            label = d if d in (1, 2, 3) else "ge4"
            hist[(label, ok)] = hist.get((label, ok), 0) + 1
            gh[(label, ok)] = gh.get((label, ok), 0) + 1
            if (d == 2) != ok:
                mismatch += 1
            if d == 4:
                ge4.append(M)
        ghist[gi] = gh
    assert hist == {(3, True): 315, (2, True): 336, (3, False): 244, ("ge4", False): 130}, hist
    assert ghist == {
        "g1_rows_le1": {(3, True): 289, (2, True): 336},
        "g2_multi1": {(3, False): 197, (3, True): 26, ("ge4", False): 27},
        "g3_multi2": {("ge4", False): 103, (3, False): 47}}, ghist
    assert mismatch == 315
    assert len(ge4) == 130
    s2, s3 = set(g2), set(g3)
    assert sum(1 for M in ge4 if M in s2) == 27 and sum(1 for M in ge4 if M in s3) == 103
    wit_rows = []
    for M in sorted(ge4)[:8]:
        pl = find_plan(M, 4, full4, maxdepth=4)
        assert pl is not None and pl["depth"] == 4 and tree_frames(pl["tree"]) == 4, M
        ok = 0
        for truth in neighbors(M, 4):
            got, tr = run_plan(pl, truth)
            assert got == truth, (M, truth)
            ok += 1
        assert ok == 17
        wit_rows.append(list(M))
    assert len(wit_rows) == 8
    wit_ok = 8
    assert analyze((0, 0, 0, 0), 4, full4)["depth"] == 3
    assert analyze((0, 0, 0, 1), 4, full4)["depth"] == 3
    out = {
        "predicate": dict(k=3, tested=512, matches=512, true_count=130,
                          true_by_multi={str(k): v for k, v in (
                              (0, 64), (1, 66))},
                          pred_by_multi={"%d,%s" % (k, ok): v for (k, ok), v in pred_hist.items()},
                          depth2_set_equal_spaces=["full", "one", "menu", "menu1"],
                          none2=24, examples={str(list(M)): pred2(M, 3) for M in ex}),
        "k4sample": dict(states=1025, hist={"(%s,%s)" % (d, ok): v for (d, ok), v in hist.items()},
                         group_hist={g: {"(%s,%s)" % (d, ok): c for (d, ok), c in h.items()}
                                     for g, h in ghist.items()},
                         mismatch=315, ge4=130, witnessed_4frame=wit_ok,
                         witness_rows=wit_rows,
                         all_empty_depth=3,
                         sample_split=dict(rows_le1=625, multi1=250, multi2=150)),
        "summary": dict(predicate_matches=512, predicate_true=130,
                        predicate_true_multi0=64, predicate_true_multi1=66,
                        k4_mismatch=315, k4_ge4=130, k4_witnessed=wit_ok,
                        k4_hist={"(%s,%s)" % (d, ok): c for (d, ok), c in hist.items()},
                        k4_group_hist={g: {"(%s,%s)" % (d, ok): c for (d, ok), c in h.items()}
                                       for g, h in ghist.items()}),
        "queries": dict(full3=208, one3=104, none3=26, menu3=98, menu1_3=56, full4=1280),
    }
    for k, v in out.items():
        record(BASE, k, v, write)
    print("verify time", round(time.time() - t0, 1))
    return out["summary"]


if __name__ == "__main__":
    print(run())
