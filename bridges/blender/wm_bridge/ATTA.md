# Atta delivery manifest adapter

`atta_receipt.py` is a read-only, pure-standard-library verifier for the public
Atta `atta.deliver/v3` JSON manifest. It is intentionally placed in the
out-of-wheel `wm_bridge` adapter: lingshu core does not import `atta` or `bpy`,
and no Atta source is copied here. The field mapping supports both legacy Atta
`1.3.2` (`atta/engine.py` at baseline commit `916c4a04`, which sets
`method: "atta.deliver/v3"`) and Atta `1.3.5beta` (`gauss-core`,
`atta/core/kernel.py`, which omits `method` and identifies the producer via
`version` and `codename`); it is not an Atta runtime API.

```sh
python -m wm_bridge.cli validate-atta /path/to/delivery-directory
python -m wm_bridge.cli validate-atta /path/to/delivery-directory \
  --manifest model_manifest.json
python -m wm_bridge.cli validate-atta /path/to/delivery-directory \
  --allow-degraded  # explicit opt-in; degraded is not pass
python -m wm_bridge.cli validate-atta /path/to/delivery-directory \
  --allow-partial   # explicit opt-in; partial delivery is not complete evidence
```

Exit status is `0` only when the manifest is structurally valid, its verdict is
accepted, and every successful file row matches its byte count and SHA-256.
By default the delivery must also be complete: no export errors or failed rows.
Explicit `--allow-partial` accepts declared failures without hashing those rows;
it does not waive validation of successful rows or malformed JSON (including
non-finite exponent values such as `1e999` at any nesting depth).
Otherwise exit status is `2`. Unknown schemas and invalid producer identities
(`method` mismatch, or missing both `method` and a non-empty `version`) fail
closed. When present, `1.3.5beta` fields (`codename`, `bevel_policy`, and
per-file `backend`, `units` in `{"mm", "m"}`, `n_parts`, `n_tris`, `parts`)
are also type-checked and preserved in the summary (`glb` rows report `"m"`
while `"obj"`/`"stl"`/`"3mf"`/`"step"`/`"dxf"`/`"svg_drawing"` rows report
`"mm"`). The scene root is
a path-containment boundary. The verifier reads the manifest and payloads through
the repository's local regular-file helper. It checks each payload's byte count
and digest on the same open handle. Relative paths are preferred. Atta may write
absolute paths; these are accepted only when they resolve inside the explicitly
provided root. For portable handoffs, place the manifest and all referenced
files below one directory and use relative paths.

## `files[]` is one row per file, not per format

Atta exports a separate mesh file for every assembly part
(`atta/assembly.py:1534-1544` writes `<stem>_<part>.obj` / `.stl`), so an
eight-part assembly produces eight rows with `format: "obj"`. The verifier
therefore keys uniqueness on `(format, part)`, not on `format` alone, and
propagates `part` into the normalized summary so provenance survives. A row
with `ok: false` is a **declared export failure**: it may omit `path`, `bytes`
and `sha256`, is never hash-verified, and is reported as such instead of being
misdiagnosed as a missing or corrupt file.

## Adapter `status` includes export errors and declared failed rows

Atta computes `status = "ok" if files and not errors else ("partial" if files
else "failed")` (`atta/engine.py:2024`, `:2169` in 1.3.2; `atta/core/kernel.py`
in 1.3.5beta). A manifest can therefore carry
`verify.verdict: "pass"` while `errors` still lists omitted exports — for
example a STEP part skipped because its B-rep backend was unavailable, or a
`.blend` row rejected when `blender_studio` is unavailable while zero-Blender
native exports (`.glb`, `.3mf`, `.stl`, `.obj`, `.dxf`, `.svg_drawing`) succeed. Such a
delivery is **partial**, and the adapter rejects it by default rather than
silently promoting it to complete evidence. Pass `allow_partial=True` (or
`--allow-partial`) to accept it deliberately; the returned summary then carries
`status`, `errors`, `file_count`, `verified_file_count` and
`failed_file_count` so a caller cannot mistake a partial asset for a whole one.
The adapter also reports `partial` whenever any file row has `ok: false`, even
if `errors` is empty, absent or null. This is an adapter completeness check,
not a change to Atta's producer formula. Absent/null `errors` remain normalized
to `[]`; nonempty `errors` still make an otherwise successful delivery partial.
Empty `files` remain invalid even with `allow_partial=True`.

The summary preserves `model_id`, `spec_hash`, `mesh_hash`, verification verdict,
file hashes, and an explicit synthetic-ground-truth marker. This adapter does
**not** open the saved verification receipt path, reconstruct the Atta mesh,
prove an RGB-to-3D reconstruction, or promote a tessellated GLB/OBJ/STL to exact
CAD evidence. `exact: false` on a delivery manifest means exported mesh files
are derivatives; the geometry verdict remains Atta's verification receipt.
A passing manifest is not independent evidence if its producer is also the
only source of the claimed ground truth.

It does not call the existing `wm_bridge.manifest.verify`: Atta file records
use `{path, bytes, sha256}`, while wm_bridge's own manifest uses raw/LF hashes.
These are distinct file protocols.

## Zero-Blender geometry supply (`atta_supply.py` / `import-atta`)

`atta_supply.py` turns a verified Atta delivery directory into a portable,
deterministic `wm_bridge` asset bundle (`mesh.obj`, `mesh.mtl`,
`supply_receipt.json`, and optional `wm_bridge.manifest/1`) without Blender or
an Atta runtime:

```sh
python -m wm_bridge.cli import-atta /path/to/delivery-directory \
  --out /path/to/supply-bundle \
  --manifest-out /path/to/supply_manifest.json
```

1. **Receipt gate first**: `supply_from_atta()` runs `verify_atta_receipt()`
   before creating or writing anything in `--out`, and rejects `--out` when it
   equals or lies inside `scene_dir`.
2. **Units & axes contract**: Verified `.obj` rows are scaled from declared
   units (`mm` -> `1e-3`, `m` -> `1.0`) into **metres, Z-up** and written via
   `wm_bridge.geom.write_obj()` with `# normalize: scale=1.0
   center=(0.000000,0.000000,0.000000)` and canonical triangle ordering. That
   bundle round-trips cleanly through `wm_bridge.geom.parse_obj()` and loads
   into `lingshu.world.mesh3d.register_mesh(..., axis_swap=True)` (which applies
   the `det=+1` Z-up -> Y-up rotation once at load time).
3. **Portable provenance**: `supply_receipt.json` (`wm_bridge.atta_supply/1`)
   records source hashes, output hashes, bbox/signed-volume/watertightness
   facts, and explicit `synthetic_ground_truth: True` with zero host absolute
   paths. Tessellated OBJ derivatives remain visual/mesh evidence only, not exact
   CAD or real-camera RGB-to-3D reconstruction proof.
