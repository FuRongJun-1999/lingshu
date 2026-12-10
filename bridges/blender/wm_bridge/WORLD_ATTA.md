# World-Atta static & kinematic sweep replay provider

`world_atta.py` is a read-only external actual provider for synthetic
World-Atta fixtures. It consumes `oracle.jsonl` through `wm_bridge.oracle.read_oracle()`,
does not import Atta, Blender, NumPy, or `lingshu.world`, and never writes
memory or world state.

## Motion modes

1. **`static_snapshot` (default / omitted)**:
   Only `export_frame=0` and `tick=0` are accepted. Any non-zero tick raises
   `WorldAttaProviderError` instead of returning an empty frame.
2. **`kinematic_sweep`** (from `wm_bridge.atta_motion`):
   Accepts contiguous ticks `0..N-1` with identical entity coverage at every
   tick and an integer `export_frame` inside `0..N-1`. Missing or out-of-range
   ticks still fail closed with `WorldAttaProviderError`.

```sh
python -m wm_bridge.atta_motion import-motion sweep_motion.json \
  --out /path/to/world-atta-scene \
  --driver-unit deg \
  --tick-hz 10
```

```python
from wm_bridge.world_atta import (
    load_scene,
    ticks,
    iter_ticks,
    actual_at_tick,
    as_observations,
)

scene = load_scene("/path/to/world-atta-scene")
for tick in ticks(scene):
    observations = as_observations(scene, tick=tick)
    actual = actual_at_tick(scene, tick=tick)
```

- Rows are sorted deterministically by entity id and returned as deep copies.
- Each observation from `as_observations()` retains the original row under
  `oracle`, preserves optional `rot_quat`, `has_collision`, and `part_in_collision`,
  and marks `kind=synthetic_ground_truth` (for `static_snapshot`) or
  `kind=synthetic_kinematic_ground_truth` (for `kinematic_sweep`) with
  `provenance.synthetic=true`.

## Evidence boundary (E1 synthetic)

`kinematic_sweep` captures deterministic SE(3) assembly mate solutions and
mesh intersection metadata emitted by Atta `sweep_motion()`. It is **not**
real-camera evidence, a rigid-body physics dynamics simulator, or an independent
RGB-to-3D reconstruction benchmark. `joint_deg` is populated only when
`--driver-unit deg` is explicitly declared.

No World-Atta dataset is vendored in this repository. Tests construct tiny
JSONL fixtures in temporary directories.
