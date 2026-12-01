"""Reconstruction checks with small images and independently specified objects."""

from types import SimpleNamespace

import numpy as np
import pytest

from lingshu.world.recon import (
    aggregate, gt_masks, real_annotate, recon2d, segment_edges, segment_graph,
    vprim_producer, w2_entity, w2_utility,
)
from lingshu.world.recon.reconstruct import group_parts


def test_region_maps_reconstruct_and_preserve_a_known_image():
    image = np.full((24, 32, 3), 20, dtype=np.uint8)
    image[6:18, 8:20] = [223, 40, 40]
    labels, n_labels, _ = segment_graph.segment(image, min_size=12)
    assert n_labels == 2
    assert np.unique(labels[6:18, 8:20]).size == 1
    assert labels[0, 0] != labels[10, 10]

    primitives = vprim_producer.produce(
        image, view_id="cam0", segmenter="graph", min_pixels=24)
    assert len(primitives) == 2
    assert {tuple(v["bbox"]) for v in primitives} == {(0, 0, 31, 23), (8, 6, 19, 17)}
    desc = w2_entity.build_entity_map(image, segmenter="graph", min_pixels=24)
    recon = recon2d.reconstruct(desc)
    np.testing.assert_array_equal(recon, image)
    assert {tuple(item["bbox"]) for item in w2_entity.consume_entities(desc)} == {
        tuple(v["bbox"]) for v in primitives
    }
    report = w2_utility.preservation(image, recon, segmenter="graph", min_pixels=24)
    assert report["matched"] == 2
    assert report["iou_median"] == pytest.approx(1.0)


def test_edge_labels_and_rle_preserve_four_neighbor_components():
    mask = np.array([[1, 1, 0, 0], [0, 1, 0, 1], [0, 0, 1, 1]], dtype=bool)
    labels, count = segment_edges.label_components(mask)
    assert count == 2
    assert labels[0, 0] == labels[1, 1] > 0
    assert labels[1, 3] == labels[2, 2] > 0
    assert labels[0, 0] != labels[2, 2]
    encoded = recon2d.encode_mask_compact(mask)
    np.testing.assert_array_equal(recon2d.decode_mask_compact(encoded, mask.shape), mask)


def test_mask_evaluation_refuses_ambiguous_truth_and_duplicate_detections():
    obj = SimpleNamespace(color=(255, 0, 0))
    same_chroma = SimpleNamespace(color=(120, 0, 0))
    scene = SimpleNamespace(entities=[obj, same_chroma])
    with pytest.raises(gt_masks.MaskError):
        gt_masks.gt_masks(scene, "cam0", np.zeros((4, 4, 3), dtype=np.uint8))
    assert gt_masks.mask_iou([[True, False]], [[True, True]]) == pytest.approx(0.5)

    regions = [{"bbox": [1, 1, 4, 4]}, {"bbox": [1, 1, 4, 4]}]
    matched = real_annotate.match(regions, [{"name": "box", "bbox": [1, 1, 4, 4]}])
    assert matched["matched"] == 1
    assert matched["recall"] == 1.0
    assert matched["precision"] == 0.5


def test_aggregation_considers_next_pair_when_nearest_pair_is_sparse():
    def region(coords, color):
        mask = np.zeros((24, 30), dtype=bool)
        for x, y in coords:
            mask[y, x] = True
        ys, xs = np.nonzero(mask)
        return {"mask": mask, "pixels": int(mask.sum()), "color": color,
                "bbox": [xs.min(), ys.min(), xs.max(), ys.max()]}

    sparse = [region([(1, 1), (7, 7)], (0, 0, 255)),
              region([(1, 7), (7, 1)], (0, 0, 255))]
    dense = [
        region([(x, y) for x in range(left, left + 4) for y in range(10, 14)], (255, 0, 0))
        for left in (15, 19)
    ]
    merged, *unmerged = aggregate.aggregate(sparse + dense, max_rounds=1, min_fill=0.2)
    assert merged["n_parts"] == 2
    assert merged["pixels"] == 32
    assert merged["bbox"] == [15, 10, 22, 13]
    assert len(unmerged) == 2 and all(item["n_parts"] == 1 for item in unmerged)


def test_motion_grouping_rejects_transitive_incompatible_parts():
    def track(name, speed, offset):
        return {"tid": name, "points": [
            {"tick": tick, "center": [offset + tick * speed, 0, 0]}
            for tick in range(4)
        ]}

    parts = [track("a", 1.0, 0), track("b", 1.05, 2), track("c", 1.1, 4)]
    result = group_parts.group_by_motion(parts, rel_std_tol_m=0.08)
    groups = [set(group["member_tids"]) for group in result["groups"]]
    assert sorted(map(len, groups)) == [1, 2]
    assert set.union(*groups) == {"a", "b", "c"}
    assert all(not {"a", "c"} <= group for group in groups)
