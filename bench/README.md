# World-model benchmark

## RGB-D view selection with a held-out image

Use the [TUM RGB-D Freiburg 1 XYZ recording and calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) with OpenCV, NumPy and SciPy. The archive used here has MD5 `6ff22ca27c397385dde35009c60e3f6d`. Extract the original directory with its RGB, depth and ground-truth indexes.

```sh
python bench/bench_rgbd_view_route.py /path/to/rgbd_dataset_freiburg1_xyz
```

The replay pairs images, depth and motion capture within 20 ms. It samples 12 evenly spaced starts from 796 synchronized frames. Each window uses nine depth frames up to the start and a recorded candidate pose 12 frames later. The motion-capture trajectory supplies poses for mapping, the candidate and scoring. Only an accepted route requests the held-out RGB image. SIFT matches and PnP then estimate its camera center using the original RGB-D frame. The target depth is never input to localization.

The static grid uses 5 cm spacing, one voxel of obstacle inflation and strict unknown-space exclusion. `integrate_registered_depth` projects voxel centers with a rectified y-up camera, using half the voxel diagonal plus a 1 cm sensor margin. A surface takes priority over free-space evidence. Sampled free cells do not guarantee physical clearance.

| Frames | SIFT/PnP inliers | Center error | Rotation error |
| --- | ---: | ---: | ---: |
| 24 → 36 | 292 | 7.55 mm | 0.704° |
| 92 → 104 | 83 | 20.56 mm | 0.365° |

Both accepted views met the 80 mm / 5° localization thresholds. Ten windows stopped at the starting cell without requesting a frame. All twelve occupied controls were rejected, ten already at the start and two at the endpoint. The recorded poses provide an offline replay. There is no physical movement or live acquisition in this test.

## Real multiview camera localization

`bench_middlebury_views.py` replays the three TempleRing windows 1–4, 17–20 and 33–36. Run it from the repository root against the official unmodified archive. Each line of output records the image order, calibration-relative pose error, route outcome and any map-boundary or visibility diagnostics. The published camera centers supply the start position, requested viewpoint and scoring reference. SfM receives only image pixels and camera intrinsics. [Middlebury multiview data](https://vision.middlebury.edu/mview/data/)

```sh
python bench/bench_middlebury_views.py /path/to/templeRing.zip
python bench/bench_middlebury_views.py /path/to/templeRing.zip --interior
```

Local CPU results on 2026-12-04 with archive SHA-256 `5f871fe96d25f510eac026c66c3a4c38229326260986e9926cba8a64e88c8359`. The default holds out the fourth image. `--interior` uses the first, third and fourth images as the initial map and holds out the second. Position error uses the distance between the first two input cameras in each ordering as one unit.

| Image window | Fourth image position error | Fourth image rotation error | Interior position error | Interior rotation error |
|---|---:|---:|---:|---:|
| 1–4 | 0.0301 | 0.331° | 0.0068 | 0.099° |
| 17–20 | 0.0120 | 0.149° | 0.0057 | 0.191° |
| 33–36 | 0.1099 | 0.910° | 0.0280 | 0.437° |

Direct four-image reconstruction registered each held-out photo. Active replay declined all six route requests before requesting a photo. Each fourth camera was outside the initial volume. After widening the volume to include it, the goal voxel was still unknown. For the three interior requests, the start and goal were inside the volume but both voxels were unknown. These are offline measurements on 12 distinct photographs.

## Prediction and inference

`bench_world_inference.py` complements the prediction benchmark below with
fixed dense/sparse observation histories and inference timings. Run it unchanged
in a baseline checkout and the candidate checkout, then compare their JSON:

```powershell
python -X utf8 -B bench/bench_world_inference.py --output artifacts/inference_after.json
python -X utf8 -B bench/bench_world_inference.py --compare artifacts/inference_before.json artifacts/inference_after.json
```

It records individual timings, the median of five repeats, history fingerprints,
result fingerprints, and source fingerprints. Timings exclude history/model
construction and are measurements, not CI pass thresholds or total loop speed.
The comparison identifies changed inference results explicitly. Protocol,
relation qualification changes, and measured limits are documented in
[the inference iteration report](../docs/world_inference_iteration.md).

`bench_world.py` uses the existing simulator and observation-based models. It
requires only the Python standard library. Run from the repository root:

```powershell
python -X utf8 -B bench/bench_world.py --output artifacts/world_before.json
# Apply the model patch; keep this benchmark unchanged.
python -X utf8 -B bench/bench_world.py --output artifacts/world_after.json
python -X utf8 -B bench/bench_world.py --compare artifacts/world_before.json artifacts/world_after.json
```

The default is ten seeds (0–9). There are nine controlled cases: full-observation
wandering, pursuit, and patrol; alternating observations of constant motion;
pursuit with round-robin, random, or curiosity observation budgets; and unified
model occlusion and relation reversal. Learners receive 12 full-observation
warmup steps, then 40 evaluation steps; unified cases use 24 evaluation steps
after warmup. The linear and unified cases use explicitly prescribed positions.
They test known mechanisms, not unseen real-world tasks.

Predictions are scored **before** the new observations are fed back into the
model. The learner then updates its statistics online. This benchmark is not a
frozen-parameter held-out evaluation; `WorldLearner.eval_phase()` provides that
separate protocol. Sparse cases use budget 1 (linear) or 2 (pursuit); their scorer
can see the whole simulated world, while the learner receives only its selected
observations. All cases start with known entity IDs. The curiosity case measures
the existing selection rule via `_select`, not the entire `explore_tick` loop.

Each output records per-seed results, mean summaries, Python version, Git HEAD,
four original model source hashes, and hashes of the actual world trajectories
with random entity IDs removed. The comparison rejects changes to the recorded
configuration or trajectories. Source hashes identify modifications; Git HEAD
alone does not identify uncommitted source. Keep the benchmark script fixed too.

| Metric | Meaning |
|---|---|
| `mean_distance`, `rmse_distance` | Euclidean point prediction error |
| `point_hit_rate` | Error strictly below the same fixed 0.5 threshold |
| `naive_*` | Previous physical position as an external audit baseline |
| `bound_coverage` | Actual position inside the model's own reported radius |
| `mean_bound` | Mean radius; report alongside coverage to expose widening |
| `prediction_coverage` | Fraction of actual entities for which a prediction exists |
| `samples` | Number of scored entity/tick predictions |

Coverage alone cannot establish better point predictions. The radii are
heuristic reachable-region allowances, not calibrated probabilities. Elapsed
time is informational; this benchmark is not a performance microbenchmark.
The contract probes also check anonymous association, no-sample verification,
repeated evidence verification, and horizon metadata. Moving-entity multi-step
behavior is covered by the upstream horizon regression tests.

## Changed contracts

**Callers must migrate their rate thresholds and empty-result handling.** See
the [v2 migration guide](../docs/world_model_metrics_migration.md) for old-range
field mapping, version checks, and `None`-safe examples. Learning curves and
policy comparisons also identify their metric version.

- `WorldLearner.eval_phase()` and `CuriosityExplorer.probe()` return
  `metric_version=2`. Learned, naive, and oracle rates now use the same point
  threshold; `bound_coverage` is separate. Oracle gap uses common entity/tick
  outcomes only.
- Unverified rates and losses return `None` (JSON `null`) when there are no
  samples. Unified/seven-layer `hit_rate` remains the legacy **range coverage**
  field; their separate `point_hit_rate` measures point hits. Rolling range rates
  are not directly comparable with learner point rates.
- Spatial `predict`/`generate` retain upstream multi-step extrapolation and carry
  the requested `target_tick`. `masked_loss` rejects `mask_last != 1`; it is a
  time-aware linear diagnostic, not a gradient update.
- Anchor `verify_anchor()` is an idempotent read. Submit new qualified evidence
  to advance stability, subject to the existing minimum channel count and time
  interval. Use `observation_tick` for same-time channel grouping
  and `evidence_id` for same-channel deduplication. Without these optional
  arguments, each submission is a new evidence event; the API cannot infer that
  an upstream sender resent identical physical evidence.

Regression tests: `tests/test_world_observation_contracts.py` and
`tests/test_pursuit_prediction.py`. See the
[two-stage analysis](../docs/world_model_optimization.md) and
[recorded evidence](results/world_model/20261010/README.md).
