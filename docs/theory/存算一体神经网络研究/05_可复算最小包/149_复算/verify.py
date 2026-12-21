# -*- coding: utf-8 -*-
"""Verification for chapter 149: full k=4 prior census (conjugacy orbits), exact depth-2 criterion, depth distribution."""
from pathlib import Path
import sys, json, time, itertools, argparse, importlib.util
from collections import Counter
from hashlib import sha256
from multiprocessing import Pool

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path[:0] = [str(ROOT / "36_复算"), str(ROOT / "130_复算")]

def _load148():
    spec = importlib.util.spec_from_file_location("verify148", ROOT / "148_复算" / "verify.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify148"] = mod
    spec.loader.exec_module(mod)
    return mod

V148 = _load148()
analyze = V148.analyze
neighbors = V148.neighbors
response = V148.response
queries = V148.queries
qset = V148.qset
menu_masks = V148.menu_masks
menu_patterns = V148.menu_patterns
run_plan = V148.run_plan
find_plan = V148.find_plan
tree_ser = V148.tree_ser
tree_frames = V148.tree_frames
tree_nodes = V148.tree_nodes
tree_leaves = V148.tree_leaves
from artifact import record, digest

K = 4
PERMS = list(itertools.permutations(range(K)))
FULL4 = queries(4)
QM4 = qset(menu_masks(4), menu_patterns(4))
D147 = "73fd8687bfe56405a49ac3a5ba6e623bdf10ea2782a48d759bcd9aee870773ad"
D135 = "b09030119eb4a77bb53113541109d3116fbac61cf55102f6c8c2b3898864b478"
D148 = "54368ce2dc29725017c54c81feafcab45a03a6b6ae9b30424be75024365b7d50"

def conj(M, sigma):
    k = len(M)
    out = [0] * k
    for i in range(k):
        for t in range(k):
            if M[i] >> t & 1:
                out[sigma[i]] |= 1 << sigma[t]
    return tuple(out)

def canonical(M):
    return min(conj(M, s) for s in PERMS)

def all_orbits():
    seen = {}
    reps = {}
    for M in itertools.product(range(1 << K), repeat=K):
        if M in seen:
            continue
        orb = set(conj(M, s) for s in PERMS)
        rep = min(orb)
        for X in orb:
            seen[X] = rep
        reps[rep] = len(orb)
    return seen, reps

def row_sets(M):
    return [[t for t in range(K) if x >> t & 1] for x in M]

def multi_rows(M):
    return sum(1 for r in row_sets(M) if len(r) > 1)

def q4(M):
    rows = row_sets(M)
    if any(len(r) > 1 for r in rows):
        return False
    vals = [r[0] for r in rows if r]
    n = len(vals)
    if n < 2:
        return False
    mult = sorted(Counter(vals).values(), reverse=True)
    if len(mult) == n:
        return True
    return n == 4 and mult == [2, 1, 1]

def cell(M):
    rows = row_sets(M)
    vals = [r[0] for r in rows if r]
    mult = sorted(Counter(vals).values(), reverse=True)
    return "%d|%s" % (len(vals), json.dumps(mult, separators=(",", ":")))

def pred2(M, k=K):
    rows = row_sets(M)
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

def perm_mask(R, sigma):
    out = 0
    for t in range(K):
        if R >> t & 1:
            out |= 1 << sigma[t]
    return out

def perm_query(q, sigma):
    R, items = q
    return (perm_mask(R, sigma), tuple(sorted(sigma[i] for i in items)))

def _depth_job(M):
    rf = analyze(M, K, FULL4)
    rm = analyze(M, K, QM4)
    df = rf["depth"] if rf["identifiable"] else "no"
    dm = rm["depth"] if rm["identifiable"] else "no"
    return (M, df, dm)

def unser(node):
    if node is None:
        return None
    q = node["q"]
    return ((q[0], tuple(q[1])), {bm: unser(c) for bm, c in node["children"]})

def plan_entry(M, ql, depth_bound):
    pl = find_plan(M, K, ql, maxdepth=depth_bound)
    assert pl is not None, M
    frames = tree_frames(pl["tree"])
    assert frames == pl["depth"] == depth_bound, (M, frames, pl["depth"])
    plan = {"qlist": ql, "states": neighbors(M, K), "tree": pl["tree"], "depth": frames}
    for truth in plan["states"]:
        got, tr = run_plan(plan, truth)
        assert got == truth, (M, truth)
    return {"rows": list(M), "frames": frames, "nodes": tree_nodes(pl["tree"]),
            "leaves": tree_leaves(pl["tree"]), "tree": tree_ser(pl["tree"])}

def _plan_job(arg):
    M, space = arg
    ql = FULL4 if space == "full" else QM4
    return plan_entry(M, ql, 4)

def verify_plans(data, space, expect_reps, frames_max):
    ql = FULL4 if space == "full" else QM4
    seen = set()
    frames_hist = Counter()
    nodes_sum = 0
    for item in data["plans"]:
        M = tuple(item["rows"])
        seen.add(M)
        assert item["frames"] <= frames_max, M
        assert item["frames"] == 4 or item["frames"] == 2, (M, item["frames"])
        tree = unser(item["tree"])
        assert tree_frames(tree) == item["frames"], M
        assert tree_nodes(tree) == item["nodes"] and tree_leaves(tree) == item["leaves"], M
        frames_hist[item["frames"]] += 1
        nodes_sum += item["nodes"]
        plan = {"qlist": ql, "states": neighbors(M, K), "tree": tree, "depth": item["frames"]}
        for truth in plan["states"]:
            got, tr = run_plan(plan, truth)
            assert got == truth, (M, truth)
    assert seen == expect_reps, (len(seen), len(expect_reps), len(seen - expect_reps), len(expect_reps - seen))
    return dict(frames_hist={str(k): v for k, v in frames_hist.items()}, nodes_sum=nodes_sum)

def run(write=False):
    t0 = time.time()
    assert len(FULL4) == 1280 and len(QM4) == 162
    seen, reps = all_orbits()
    assert len(seen) == 65536 and len(reps) == 3044
    burnside = (65536 + 6 * 1024 + 3 * 256 + 8 * 64 + 6 * 16) // 24
    assert burnside == 3044
    osz = Counter()
    for rep, size in reps.items():
        osz[size] += 1
    assert dict(osz) == {1: 4, 3: 4, 4: 28, 6: 32, 8: 16, 12: 496, 24: 2464}, dict(osz)
    assert sum(reps.values()) == 65536
    # query-space closure under S4 and response equivariance
    FS = set(FULL4); MS = set(QM4)
    assert len(FS) == 1280 and len(MS) == 162
    import random
    rng = random.Random(149)
    rng_states = rng.sample(list(itertools.product(range(1 << K), repeat=K)), 20)
    rng_queries = rng.sample(FULL4, 30) + rng.sample(QM4, 20)
    for sigma in PERMS:
        assert set(perm_query(q, sigma) for q in FULL4) == FS
        assert set(perm_query(q, sigma) for q in QM4) == MS
        for M in rng_states:
            Cs = conj(M, sigma)
            for q in rng_queries:
                R, items = q
                Rq, qi = perm_query(q, sigma)
                assert sorted(response(Cs, Rq, qi)) == sorted(response(M, R, items))
    keys = sorted(reps)
    with Pool(16) as pool:
        res = pool.map(_depth_job, keys, chunksize=8)
    assert len(res) == 3044
    full_hist = Counter(); menu_hist = Counter(); joint = Counter()
    by_multi = {}; cells = {}; p_rel = Counter()
    canon_depth = {}
    q4_count = 0; g1_count = 0; g1_two = 0
    rows_out = []
    for (M, df, dm) in res:
        size = reps[M]
        assert df in (2, 3, 4) and dm in (2, 3, 4), (M, df, dm)
        assert dm >= df, (M, df, dm)
        full_hist[df] += size; menu_hist[dm] += size; joint["%s/%s" % (df, dm)] += size
        mr = multi_rows(M)
        key = "%d|%s" % (mr, df)
        by_multi[key] = by_multi.get(key, 0) + size
        qq = q4(M); p2 = pred2(M)
        assert qq == (df == 2), (M, df, qq)
        assert (2 == df) <= p2, M
        if qq:
            nq = sum(1 for r in row_sets(M) if r)
            assert (dm == 2) == (nq >= 3), (M, dm, nq)
        p_rel["%s|%d" % (str(p2).lower(), df)] = p_rel.get("%s|%d" % (str(p2).lower(), df), 0) + size
        if all(len(r) <= 1 for r in row_sets(M)):
            g1_count += size
            if qq:
                g1_two += size
            ck = cell(M)
            cells.setdefault(ck, Counter())[df] += size
        if qq:
            q4_count += size
        rows_out.append({"rows": list(M), "size": size, "depth_full": df, "depth_menu": dm,
                         "q4": qq, "pred2": p2, "multi_rows": mr})
        canon_depth[M] = df
    assert dict(full_hist) == {2: 336, 3: 25235, 4: 39965}, dict(full_hist)
    assert dict(menu_hist) == {2: 264, 3: 7481, 4: 57791}, dict(menu_hist)
    assert dict(joint) == {"2/2": 264, "2/3": 72, "3/3": 7409, "3/4": 17826, "4/4": 39965}, dict(joint)
    assert dict(p_rel) == {"true|2": 336, "true|3": 893, "false|3": 24342, "false|4": 39965}, dict(p_rel)
    assert dict(by_multi) == {"0|2": 336, "0|3": 289, "1|3": 4924, "1|4": 576, "2|3": 10656, "2|4": 7494, "3|3": 7752, "3|4": 18868, "4|3": 1614, "4|4": 13027}, dict(by_multi)
    orb_full = Counter(r["depth_full"] for r in rows_out)
    orb_menu = Counter(r["depth_menu"] for r in rows_out)
    assert dict(orb_full) == {2: 24, 3: 1182, 4: 1838}, dict(orb_full)
    assert dict(orb_menu) == {2: 19, 3: 363, 4: 2662}, dict(orb_menu)
    assert q4_count == 336 and g1_count == 625 and g1_two == 336
    assert pred2((0, 0, 0, 0)) and q4((0, 0, 0, 0)) is False
    want_cells = {"0|[]": {"3": 1}, "1|[1]": {"3": 16}, "2|[1,1]": {"2": 72}, "2|[2]": {"3": 24},
                  "3|[1,1,1]": {"2": 96}, "3|[2,1]": {"3": 144}, "3|[3]": {"3": 16},
                  "4|[1,1,1,1]": {"2": 24}, "4|[2,1,1]": {"2": 144}, "4|[2,2]": {"3": 36},
                  "4|[3,1]": {"3": 48}, "4|[4]": {"3": 4}}
    got_cells = {k: {str(d): c for d, c in v.items()} for k, v in cells.items()}
    assert got_cells == want_cells, got_cells
    # depth-2 and depth-4 witness plans
    reps2 = [M for M in keys if canon_depth[M] == 2]
    reps4 = [M for M in keys if canon_depth[M] == 4]
    reps4_menu = [M for (M, df, dm) in res if dm == 4]
    plans2 = {"k": 4, "space": "full", "plans": [plan_entry(M, FULL4, 2) for M in reps2]}
    if write:
        with Pool(16) as pool:
            p4 = pool.map(_plan_job, [(M, "full") for M in reps4], chunksize=4)
            p4m = pool.map(_plan_job, [(M, "menu") for M in reps4_menu], chunksize=4)
        plans4 = {"k": 4, "space": "full", "plans": p4}
        plans4_menu = {"k": 4, "space": "menu", "plans": p4m}
    else:
        plans4 = json.loads((BASE / "plans4.json").read_text(encoding="utf8"))
        plans4_menu = json.loads((BASE / "plans4_menu.json").read_text(encoding="utf8"))
    info2 = verify_plans(plans2, "full", set(reps2), 2)
    info4 = verify_plans(plans4, "full", set(reps4), 4)
    info4m = verify_plans(plans4_menu, "menu", set(reps4_menu), 4)
    assert info2["frames_hist"] == {"2": 24} and len(plans2["plans"]) == 24
    assert len(plans4["plans"]) == 1838 and info4["frames_hist"] == {"4": 1838}
    assert len(plans4_menu["plans"]) == 2662 and info4m["frames_hist"] == {"4": 2662}
    # cross-check chapter 135 (ball(2), 137 priors, full 1,280 frames)
    raw135 = json.loads((ROOT / "135_复算" / "k4.json").read_text(encoding="utf8"))
    assert digest(raw135) == D135
    c135 = Counter()
    for key, val in raw135["per_prior"].items():
        M = tuple(json.loads(key))
        d = canon_depth[canonical(M)]
        assert val["all"]["depth"] == d, (key, val["all"], d)
        assert (d == 2) == q4(M)
        c135[d] += 1
    assert dict(c135) == {2: 23, 3: 114}, c135
    # cross-check chapter 147 (k=3 all 512) for the contrast statement
    raw147 = json.loads((ROOT / "147_复算" / "priors.json").read_text(encoding="utf8"))
    assert digest(raw147) == D147
    c147 = Counter()
    m1_147 = Counter()
    for it in raw147["items"]:
        d = it["depth"]["full"]
        c147["%s|%d" % (it["multi_rows"] > 0, d)] += 1
        if it["multi_rows"] == 1:
            m1_147[d] += 1
    assert dict(c147) == {"False|2": 64, "True|2": 66, "True|3": 382}, c147
    assert dict(m1_147) == {2: 66, 3: 126}, dict(m1_147)
    assert sum(1 for it in raw147["items"] if it["multi_rows"] == 1) == 192
    # cross-check chapter 148 k=4 sample witness rows
    raw148 = json.loads((ROOT / "148_复算" / "k4sample.json").read_text(encoding="utf8"))
    assert digest(raw148) == D148
    assert raw148["all_empty_depth"] == 3 == canon_depth[canonical((0, 0, 0, 0))]
    for row in raw148["witness_rows"]:
        M = tuple(row)
        assert canon_depth[canonical(M)] == 4 and q4(M) is False
    assert len(raw148["witness_rows"]) == 8
    assert raw148["group_hist"] == {"g1_rows_le1": {"(2,True)": 336, "(3,True)": 289},
                                    "g2_multi1": {"(3,False)": 197, "(3,True)": 26, "(ge4,False)": 27},
                                    "g3_multi2": {"(3,False)": 47, "(ge4,False)": 103}}
    assert raw148["mismatch"] == 315 == 289 + 26
    assert 336 + 289 + 26 == 651
    assert raw148["ge4"] == 130
    # examples (2-frame and 3-frame)
    ex = {
        (0, 0, 0, 0): (False, 3), (0, 0, 0, 1): (False, 3),
        (1, 2, 4, 8): (True, 2), (0, 0, 1, 2): (True, 2),
        (0, 1, 2, 4): (True, 2), (0, 0, 1, 1): (False, 3),
        (1, 1, 2, 4): (True, 2), (1, 2, 1, 1): (False, 3)
    }
    for M, (qq, dd) in ex.items():
        assert (q4(M), canon_depth[canonical(M)]) == (qq, dd), (M, q4(M), canon_depth[canonical(M)])
    orbits_doc = {"k": 4, "states": 65536, "orbits": 3044, "orbit_sizes": {str(k): v for k, v in osz.items()},
                  "items": rows_out}
    summary = {
        "full_hist": {str(k): v for k, v in full_hist.items()},
        "menu_hist": {str(k): v for k, v in menu_hist.items()},
        "joint_hist": {str(k): v for k, v in joint.items()},
        "pred2_depth": {str(k): v for k, v in p_rel.items()},
        "by_multi_rows": {str(k): v for k, v in by_multi.items()},
        "g1": {"states": 625, "two_frame": 336, "cells": want_cells},
        "q4_states": 336, "q4_orbits": sum(1 for r in rows_out if r["q4"]),
        "orbits_by_depth": {"full": {"2": 24, "3": 1182, "4": 1838}, "menu": {"2": 19, "3": 363, "4": 2662}},
        "orbit_sizes": {str(k): v for k, v in osz.items()},
        "menu2_criterion": {"states": 264, "rule": "Q4 and n>=3", "n2_lost": 72, "n3": 96, "n4": 168},
        "depth1_states": sum(size for (M, df, dm) in res for size in [reps[M]] if df == 1),
        "full_witnesses": {"depth2": 24, "depth4": 1838, "depth4_states": 39965},
        "menu_witnesses": {"depth4": 2662, "depth4_states": 57791},
        "crosschecks": {"135_ball2": {"priors": 137, "hist": {"2": 23, "3": 114}},
                        "147_k3": {"two_frame": 130, "two_frame_multi_row": 66, "k3_multi0_all_two": 64},
                        "148_sample_witness_rows": 8},
        "verdict": "k4 full 2-frame iff Q4; full depth {2:336,3:25235,4:39965}; menu depth {2:264,3:7481,4:57791}",
    }
    queries_doc = {"k": 4, "full4": 1280, "menu4": 162, "menu_masks": 9, "menu_patterns": 18,
                   "rows_le1_states": 625, "permutations": 24, "orbits": 3044, "states": 65536}
    record(BASE, "orbits", orbits_doc, write)
    record(BASE, "summary", summary, write)
    record(BASE, "queries", queries_doc, write)
    record(BASE, "plans2", plans2, write)
    record(BASE, "plans4", plans4, write)
    record(BASE, "plans4_menu", plans4_menu, write)
    print("verify time", round(time.time() - t0, 1))
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return summary

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    print(run(write=args.write))
