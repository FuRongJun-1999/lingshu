# -*- coding: utf-8 -*-
"""Verification for chapter 150: k=4 menu cost decomposition, S4 pattern-orbit augmentation, and reservation boundaries."""
from pathlib import Path
import sys, json, time, itertools, argparse, importlib.util
from collections import Counter
from multiprocessing import Pool

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
sys.path[:0] = [str(ROOT / "36_复算"), str(ROOT / "130_复算")]

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

V149 = _load("verify149", ROOT / "149_复算" / "verify.py")
from artifact import record, digest

K = 4
PERMS = V149.PERMS
analyze = V149.analyze
qset = V149.qset
menu_masks = V149.menu_masks
menu_patterns = V149.menu_patterns
find_plan = V149.find_plan
run_plan = V149.run_plan
neighbors = V149.neighbors
response = V149.response
multi_rows = V149.multi_rows
perm_query = V149.perm_query
tree_ser = V149.tree_ser
tree_frames = V149.tree_frames
tree_nodes = V149.tree_nodes
tree_leaves = V149.tree_leaves

D149_ORBITS = "3883a4f98d341ef7ed35317ed2d5c3307538a60cec1c46ede46f9f1708eee279"
D149_SUMMARY = "c42e7f2154cc91957c6647de682ee014314a96a82d6045c9793c8e5141775b06"

ALL_MASKS = list(range(1 << K))
MENU_MASKS = menu_masks(K)
ONE_MASKS = [0] + [1 << t for t in range(K)]
NONE_MASKS = [0]

ALL_PATS = [p for p in itertools.product((0, 1, 2), repeat=K) if any(p)]
MENU_PATS = sorted(set(menu_patterns(K)))

def pat_orbit(p):
    return tuple(sorted(set(tuple(p[s[i]] for i in range(K)) for s in PERMS)))

def all_pat_orbits():
    seen = set()
    orbs = []
    for p in ALL_PATS:
        if p in seen:
            continue
        o = pat_orbit(p)
        seen.update(o)
        rep = tuple(sorted(p, reverse=True))
        orbs.append((rep, o))
    orbs.sort(key=lambda x: (-sum(x[0]), x[0]))
    return orbs

PAT_ORBS = all_pat_orbits()
ORB_MAP = {rep: o for rep, o in PAT_ORBS}
P2211 = list(ORB_MAP[(2, 2, 1, 1)])
P2110 = list(ORB_MAP[(2, 1, 1, 0)])
P1110 = list(ORB_MAP[(1, 1, 1, 0)])

MP2211 = sorted(set(MENU_PATS) | set(P2211))
MP2211_2110 = sorted(set(MP2211) | set(P2110))
MP2211_1110 = sorted(set(MP2211) | set(P1110))

SPACE_ORDER = [
    "full", "mm_fp", "fm_mp",
    "menu_p2211_2110", "menu_p2211_1110", "menu_p2211", "menu",
    "one_fp", "one_mp2211", "none_fp",
]
EXACT4_SPACES = {"full", "mm_fp", "fm_mp", "menu_p2211_2110", "menu_p2211_1110", "menu_p2211", "menu"}

SPACES = {
    "full": qset(ALL_MASKS, ALL_PATS),
    "mm_fp": qset(MENU_MASKS, ALL_PATS),
    "fm_mp": qset(ALL_MASKS, MENU_PATS),
    "menu_p2211_2110": qset(MENU_MASKS, MP2211_2110),
    "menu_p2211_1110": qset(MENU_MASKS, MP2211_1110),
    "menu_p2211": qset(MENU_MASKS, MP2211),
    "menu": qset(MENU_MASKS, MENU_PATS),
    "one_fp": qset(ONE_MASKS, ALL_PATS),
    "one_mp2211": qset(ONE_MASKS, MP2211),
    "none_fp": qset(NONE_MASKS, ALL_PATS),
}

def _depth_job(M):
    out = {}
    for name in SPACE_ORDER:
        r = analyze(M, K, SPACES[name])
        if not r["identifiable"]:
            out[name] = "no"
        elif r["depth"] == 4 and name not in EXACT4_SPACES:
            out[name] = "ge4"
        else:
            out[name] = r["depth"]
    return (M, out)

def _aug_job(args):
    M, ql = args
    r = analyze(M, K, ql)
    return (M, r["depth"] if r["identifiable"] else "no")

def _plan_entry(M, ql, depth_exact, check_lower=False):
    if check_lower:
        assert find_plan(M, K, ql, maxdepth=depth_exact - 1) is None, (M, depth_exact - 1)
    pl = find_plan(M, K, ql, maxdepth=depth_exact)
    assert pl is not None, (M, depth_exact)
    frames = tree_frames(pl["tree"])
    assert frames == pl["depth"] == depth_exact, (M, frames, pl["depth"])
    plan = {"qlist": ql, "states": neighbors(M, K), "tree": pl["tree"], "depth": frames}
    for truth in plan["states"]:
        got, tr = run_plan(plan, truth)
        assert got == truth, (M, truth)
    return {
        "rows": list(M),
        "frames": frames,
        "nodes": tree_nodes(pl["tree"]),
        "leaves": tree_leaves(pl["tree"]),
        "verified": len(plan["states"]),
        "tree": tree_ser(pl["tree"]),
    }

def run(write=False):
    t0 = time.time()
    # 1. Pin upstream chapter 149 canonical digests
    assert digest(json.loads((ROOT / "149_复算" / "orbits.json").read_text(encoding="utf-8"))) == D149_ORBITS
    assert digest(json.loads((ROOT / "149_复算" / "summary.json").read_text(encoding="utf-8"))) == D149_SUMMARY

    # 2. Verify space sizes & S4 closure
    want_sizes = {
        "full": 1280, "mm_fp": 720, "fm_mp": 288,
        "menu_p2211_2110": 324, "menu_p2211_1110": 252, "menu_p2211": 216, "menu": 162,
        "one_fp": 400, "one_mp2211": 120, "none_fp": 80,
    }
    assert {k: len(SPACES[k]) for k in SPACE_ORDER} == want_sizes
    for name in SPACE_ORDER:
        ql = SPACES[name]
        qs = set(ql)
        for s in PERMS:
            assert set(perm_query(q, s) for q in ql) == qs, name

    # 3. Verify 14 S4 pattern orbits
    assert len(PAT_ORBS) == 14
    menu_set = set(MENU_PATS)
    pat_orbs_out = []
    missing_orbs = []
    for rep, o in PAT_ORBS:
        in_m = rep in menu_set
        assert all((p in menu_set) == in_m for p in o)
        pat_orbs_out.append({"rep": list(rep), "size": len(o), "in_menu": in_m})
        if not in_m:
            missing_orbs.append((rep, o))
    assert sum(x["size"] for x in pat_orbs_out if x["in_menu"]) == 18
    assert sum(x["size"] for x in pat_orbs_out if not x["in_menu"]) == 62
    assert len(missing_orbs) == 8

    # 4. All 3,044 S4 orbits across 10 spaces
    seen, reps = V149.all_orbits()
    assert len(seen) == 65536 and len(reps) == 3044
    keys = sorted(reps)
    with Pool(16) as pool:
        res = pool.map(_depth_job, keys, chunksize=8)
    assert len(res) == 3044

    hists = {n: Counter() for n in SPACE_ORDER}
    orb_hists = {n: Counter() for n in SPACE_ORDER}
    venn = Counter()
    venn_orbs = Counter()
    mm_fp_loss_mr = Counter()
    one_fp_maxpop = Counter()
    none_id_mr = Counter()
    full2_menu3 = []
    full3_keys = []
    d2_keys = []

    for M, d in res:
        sz = reps[M]
        mr = multi_rows(M)
        for n in SPACE_ORDER:
            hists[n][str(d[n])] += sz
            orb_hists[n][str(d[n])] += 1
        if d["full"] == 2:
            d2_keys.append(M)
            if d["menu"] == 3:
                full2_menu3.append(M)
        if d["full"] == 3:
            full3_keys.append(M)
            vk = "%s|%s|%s|%s" % (d["mm_fp"], d["fm_mp"], d["menu"], d["menu_p2211"])
            venn[vk] += sz
            venn_orbs[vk] += 1
            if d["mm_fp"] == 4:
                mm_fp_loss_mr[str(mr)] += sz
        maxp = max(x.bit_count() for x in M)
        one_fp_maxpop["%d|%s" % (maxp, "no" if d["one_fp"] == "no" else "id")] += sz
        if d["none_fp"] != "no":
            none_id_mr[str(mr)] += sz

    want_hists = {
        "full": {"2": 336, "3": 25235, "4": 39965},
        "mm_fp": {"2": 336, "3": 16917, "4": 48283},
        "fm_mp": {"2": 264, "3": 21227, "4": 44045},
        "menu_p2211_2110": {"2": 336, "3": 15749, "4": 49451},
        "menu_p2211_1110": {"2": 336, "3": 13457, "4": 51743},
        "menu_p2211": {"2": 336, "3": 7409, "4": 57791},
        "menu": {"2": 264, "3": 7481, "4": 57791},
        "one_fp": {"2": 336, "3": 12797, "ge4": 19606, "no": 32797},
        "one_mp2211": {"2": 336, "3": 5641, "ge4": 4068, "no": 55491},
        "none_fp": {"2": 120, "3": 432, "no": 64984},
    }
    want_orb_hists = {
        "full": {"2": 24, "3": 1182, "4": 1838},
        "mm_fp": {"2": 24, "3": 800, "4": 2220},
        "fm_mp": {"2": 19, "3": 986, "4": 2039},
        "menu_p2211_2110": {"2": 24, "3": 747, "4": 2273},
        "menu_p2211_1110": {"2": 24, "3": 640, "4": 2380},
        "menu_p2211": {"2": 24, "3": 358, "4": 2662},
        "menu": {"2": 19, "3": 363, "4": 2662},
        "one_fp": {"2": 24, "3": 592, "ge4": 881, "no": 1547},
        "one_mp2211": {"2": 24, "3": 272, "ge4": 189, "no": 2559},
        "none_fp": {"2": 12, "3": 21, "no": 3011},
    }
    for n in SPACE_ORDER:
        assert dict(hists[n]) == want_hists[n], (n, dict(hists[n]))
        assert dict(orb_hists[n]) == want_orb_hists[n], (n, dict(orb_hists[n]))
        assert sum(hists[n].values()) == 65536 and sum(orb_hists[n].values()) == 3044

    want_venn = {
        "3|3|3|3": 7409,
        "3|3|4|4": 5716,
        "3|4|4|4": 3792,
        "4|3|4|4": 8030,
        "4|4|4|4": 288,
    }
    want_venn_orbs = {
        "3|3|3|3": 358,
        "3|3|4|4": 256,
        "3|4|4|4": 186,
        "4|3|4|4": 367,
        "4|4|4|4": 15,
    }
    assert dict(venn) == want_venn, dict(venn)
    assert dict(venn_orbs) == want_venn_orbs, dict(venn_orbs)
    assert sum(venn.values()) == 25235 and sum(venn_orbs.values()) == 1182
    assert dict(mm_fp_loss_mr) == {"1": 404, "2": 3348, "3": 4008, "4": 558}, dict(mm_fp_loss_mr)
    assert dict(one_fp_maxpop) == {
        "0|id": 1, "1|id": 624, "2|id": 12966, "2|no": 1050,
        "3|id": 17576, "3|no": 18408, "4|id": 1572, "4|no": 13339,
    }, dict(one_fp_maxpop)
    assert dict(none_id_mr) == {"0": 264, "1": 288}, dict(none_id_mr)
    assert len(d2_keys) == 24 and len(full2_menu3) == 5

    # 5. Single-orbit augmentation on all 8 missing S4 pattern orbits
    aug_rows = []
    with Pool(16) as pool:
        for rep, o in missing_orbs:
            ql = qset(MENU_MASKS, sorted(set(MENU_PATS) | set(o)))
            r2 = [analyze(M, K, ql)["depth"] for M in full2_menu3]
            r3 = pool.map(_aug_job, [(M, ql) for M in full3_keys], chunksize=16)
            d3_states = sum(reps[M] for M, dep in r3 if dep == 3)
            d3_orbs = sum(1 for M, dep in r3 if dep == 3)
            resc3 = d3_states - 7409
            resc2 = sum(reps[M] for M, dep in zip(full2_menu3, r2) if dep == 2)
            aug_rows.append({
                "orbit_rep": list(rep),
                "added_patterns": len(o),
                "total_frames": len(ql),
                "on_5_full2_menu3": r2,
                "rescued_2to3_states": resc2,
                "full3_depth3_states": d3_states,
                "full3_depth3_orbits": d3_orbs,
                "rescued_3to4_states": resc3,
            })

    want_aug = {
        (2, 2, 1, 1): (6, 216, [2, 2, 2, 2, 2], 72, 0, 358),
        (2, 2, 2, 0): (4, 198, [3, 3, 3, 3, 3], 0, 0, 358),
        (2, 2, 1, 0): (12, 270, [3, 3, 3, 3, 3], 0, 7188, 681),
        (2, 1, 1, 0): (12, 270, [3, 3, 3, 3, 3], 0, 8340, 747),
        (2, 2, 0, 0): (6, 216, [3, 3, 3, 3, 3], 0, 0, 358),
        (1, 1, 1, 0): (4, 198, [3, 3, 3, 3, 3], 0, 6048, 640),
        (2, 1, 0, 0): (12, 270, [3, 3, 3, 3, 3], 0, 5184, 587),
        (1, 1, 0, 0): (6, 216, [3, 3, 3, 3, 3], 0, 3844, 533),
    }
    for row in aug_rows:
        key = tuple(row["orbit_rep"])
        got = (
            row["added_patterns"], row["total_frames"], row["on_5_full2_menu3"],
            row["rescued_2to3_states"], row["rescued_3to4_states"], row["full3_depth3_orbits"],
        )
        assert got == want_aug[key], (key, got, want_aug[key])

    # 6. Witnesses
    one_mp2211_d2 = [_plan_entry(M, SPACES["one_mp2211"], 2, check_lower=False) for M in d2_keys]
    assert len(one_mp2211_d2) == 24
    w_depth7 = _plan_entry((3, 7, 12, 15), SPACES["one_fp"], 7, check_lower=True)
    w_depth10 = _plan_entry((3, 12, 15, 15), SPACES["one_fp"], 10, check_lower=True)
    assert (w_depth7["nodes"], w_depth7["leaves"]) == (14, 7), w_depth7
    assert (w_depth10["nodes"], w_depth10["leaves"]) == (16, 7), w_depth10

    # Unidentifiable pair proof on one_fp: (15,15,15,15) vs (15,15,15,7)
    m_all = (15, 15, 15, 15)
    m_all_nb = (15, 15, 15, 7)
    assert not analyze(m_all, K, SPACES["one_fp"])["identifiable"]
    assert all(response(m_all, r, it) == response(m_all_nb, r, it) for r, it in SPACES["one_fp"])

    # Cross-row blocking witness on R=0, items=(2,3)
    a_block1 = response((0, 0, 1, 14), 0, (2, 3))
    a_block2 = response((0, 0, 1, 15), 0, (2, 3))
    assert a_block1 == (1, 0) and a_block2 == (0, 0)

    # Assemble JSON artifacts
    subspaces_doc = {
        "k": K,
        "total_priors": 65536,
        "total_orbits": 3044,
        "spaces": [
            {
                "name": n,
                "frames": len(SPACES[n]),
                "exact4_by_menu_superset": n in EXACT4_SPACES,
                "states_hist": dict(sorted(hists[n].items())),
                "orbits_hist": dict(sorted(orb_hists[n].items())),
            }
            for n in SPACE_ORDER
        ],
        "mm_fp_3to4_by_multi_rows": dict(sorted(mm_fp_loss_mr.items())),
        "one_fp_by_max_row_popcount": dict(sorted(one_fp_maxpop.items())),
        "none_fp_identifiable_by_multi_rows": dict(sorted(none_id_mr.items())),
    }
    venn_doc = {
        "basis": "full==3 (25235 states, 1182 orbits)",
        "tuple_order": ["mm_fp", "fm_mp", "menu", "menu_p2211"],
        "cells": [
            {"key": k, "states": venn[k], "orbits": venn_orbs[k]}
            for k in sorted(venn)
        ],
        "totals": {
            "states": sum(venn.values()),
            "orbits": sum(venn_orbs.values()),
            "menu_3to4_lost_states": 25235 - 7409,
            "mm_fp_3to4_lost_states": venn["4|3|4|4"] + venn["4|4|4|4"],
            "fm_mp_3to4_lost_states": venn["3|4|4|4"] + venn["4|4|4|4"],
            "pure_interaction_states": venn["3|3|4|4"],
            "pattern_recoverable_within_menu_masks": venn["3|3|4|4"] + venn["3|4|4|4"],
        },
    }
    augment_doc = {
        "pattern_orbits_14": pat_orbs_out,
        "full2_menu3_orbits": [list(m) for m in full2_menu3],
        "single_orbit_augmentation": aug_rows,
        "two_orbit_combos": [
            {
                "name": "menu_p2211_2110",
                "added_orbits": [[2, 2, 1, 1], [2, 1, 1, 0]],
                "total_frames": len(SPACES["menu_p2211_2110"]),
                "states_hist": dict(sorted(hists["menu_p2211_2110"].items())),
                "orbits_hist": dict(sorted(orb_hists["menu_p2211_2110"].items())),
            },
            {
                "name": "menu_p2211_1110",
                "added_orbits": [[2, 2, 1, 1], [1, 1, 1, 0]],
                "total_frames": len(SPACES["menu_p2211_1110"]),
                "states_hist": dict(sorted(hists["menu_p2211_1110"].items())),
                "orbits_hist": dict(sorted(orb_hists["menu_p2211_1110"].items())),
            },
        ],
    }
    witness_doc = {
        "one_mp2211_depth2_count": len(one_mp2211_d2),
        "one_mp2211_depth2_plans": one_mp2211_d2,
        "one_fp_exact_depth7": w_depth7,
        "one_fp_exact_depth10": w_depth10,
        "one_fp_unidentifiable_pair": {
            "M": list(m_all),
            "neighbor": list(m_all_nb),
            "checked_frames": len(SPACES["one_fp"]),
            "all_equal": True,
        },
        "cross_row_blocking_example": {
            "M1": [0, 0, 1, 14],
            "M2": [0, 0, 1, 15],
            "query": {"R": 0, "items": [2, 3]},
            "ans1": list(a_block1),
            "ans2": list(a_block2),
        },
    }
    queries_doc = {
        "k": K,
        "space_sizes": want_sizes,
        "all_s4_closed": True,
        "menu_masks": MENU_MASKS,
        "one_masks": ONE_MASKS,
        "none_masks": NONE_MASKS,
        "menu_patterns": [list(p) for p in MENU_PATS],
        "p2211_patterns": [list(p) for p in P2211],
        "p2110_patterns": [list(p) for p in P2110],
        "p1110_patterns": [list(p) for p in P1110],
    }
    summary_doc = {
        "chapter": 150,
        "upstream_149_orbits_sha256": D149_ORBITS,
        "upstream_149_summary_sha256": D149_SUMMARY,
        "spaces_states": want_hists,
        "venn_states": want_venn,
        "venn_orbits": want_venn_orbs,
        "single_orbit_rescues": {
            ",".join(map(str, r["orbit_rep"])): {
                "2to3": r["rescued_2to3_states"],
                "3to4": r["rescued_3to4_states"],
                "frames": r["total_frames"],
            }
            for r in aug_rows
        },
        "witness_summary": {
            "one_mp2211_depth2_verified": 24,
            "one_fp_depth7_rows": w_depth7["rows"],
            "one_fp_depth7_nodes": w_depth7["nodes"],
            "one_fp_depth7_leaves": w_depth7["leaves"],
            "one_fp_depth10_rows": w_depth10["rows"],
            "one_fp_depth10_nodes": w_depth10["nodes"],
            "one_fp_depth10_leaves": w_depth10["leaves"],
        },
    }

    items = [
        ("subspaces", subspaces_doc),
        ("venn", venn_doc),
        ("augment", augment_doc),
        ("witness", witness_doc),
        ("queries", queries_doc),
        ("summary", summary_doc),
    ]
    want_digs = {
        "subspaces": "c8574f3959734f67",
        "venn": "8fa59023791ad405",
        "augment": "e98cbcce09d322bc",
        "witness": "f63ff8207ab7c616",
        "queries": "39cdfee30eb39a87",
        "summary": "f30319107462f905",
    }
    digs = {}
    for name, doc in items:
        record(BASE, name, doc, write=write)
        digs[name] = digest(doc)
        if not write:
            assert digs[name][:16] == want_digs[name], (name, digs[name][:16], want_digs[name])

    print("150 OK", " ".join(f"{k}:{v[:16]}" for k, v in digs.items()), f"({time.time()-t0:.1f}s)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    run(write=args.write)
