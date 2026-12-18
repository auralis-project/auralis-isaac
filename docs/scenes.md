# Apartment scenes

Use the [G1 setup](g1.md) for Auralis and Isaac Lab. In the separate bake environment
run `python -m pip install -e '.[scenes,test]'`. Keep the Isaac Lab environment on its
own USD distribution. All commands below run from the project root.

## Generate a furnished apartment

```bash
python -m auralis_isaac.prepare generate runs/example --seed 3 --area 48 --check
SCENE=runs/example/generate-000000.usdc
python -m auralis_isaac.field runs/example/field --scene "$SCENE"
python -m auralis_isaac.field runs/example/field --scene "$SCENE" --merge
LAB=runs/deps/IsaacLab/.venv/bin/python
"$LAB" -m auralis_isaac.g1 runs/example/field/field.npz runs/g1-device.npz \
  --usd runs/g1/robot.usd --apartment "$SCENE" --num-envs 64 --steps 50 \
  --record runs/example/g1.wav
```

The same USD drives the acoustic bake and the Newton collision geometry. The launcher
checks the field fingerprint, places the apartment relative to the robot and removes its
floor from the temporary collision asset because the task already supplies a ground plane.
The scene has four rooms, a corridor and box furniture. Each room has a doorway into
the corridor. The air mesh subtracts solids and partitions before assigning materials.
A closed door is a solid slab without a calibrated transmission model.

Use `--area` for 20 to 150 m², `--doors open|closed|random` and `--seed` for reproducibility.
Without an area the generator samples one. The field covers small volumes around a
receiver and a source in opposite rooms. Eight points per volume give 64 hybrid responses.
The demo starts from rest and holds the G1 upright. It does not navigate the full apartment.

## Convert static USD

```bash
python -m auralis_isaac.prepare usd runs/converted --input room.usda --limit 750 --check
```

The reader flattens transforms at default time into metres with Z up. It handles meshes,
cubes, spheres, cones, capsules, cylinders and native instance proxies. It triangulates
concave polygons and reduces each mesh per material. Set `--limit 0` to skip reduction.
Invisible and guide geometry is ignored. Point instancers and unsupported primitives
produce a warning. Export is a simplified collision scene with display colors. Keep the
original file for animation, textures and detailed rendering.

The importer uses explicit `auralis:material`, then name matches on USD material bindings,
subsets and paths. Pass `--materials mapping.json` with entries such as
`{"oak":"wood_panel","wool":"carpet_heavy"}`. Unmatched surfaces use the Auralis default.
These presets are estimates. Check assignments before using them for quantitative work.

For a custom bake add `--layout layout.json` when preparing the scene. The required keys
are `size` in metres and `sources` and `receivers`, each an array of three regular coordinate
axes with at least two increasing values per axis. Place these grids in free air.
Check closure and remove overlapping or duplicate surfaces before a hybrid run.
Only the generated apartment layout has an automatic G1 spawn and matching collision setup.

## Batch and dataset conversion

```bash
python -m auralis_isaac.prepare generate runs/collection --count 2048 --doors random
python -m auralis_isaac.prepare procthor runs/houses --input val.jsonl.gz \
  --count 1000 --randomize --check
python -m auralis_isaac.prepare replica runs/replicacad \
  --input ReplicaCAD_dataset/configs/scenes/v3_sc0_staging_00.scene_instance.json --check
```

Use a new output directory or disjoint ranges via `--start` and `--count`. Each command
writes one USDC and JSON sidecar per scene plus a JSONL index. Each row describes geometry
and provenance. `--check` also constructs an Auralis room and records closure, triangle count
and volume. It does not solve the field. For imported scenes `--randomize` samples alternative
acoustic presets by material class, using the base seed plus the scene index.

- [ProcTHOR-10K](https://github.com/allenai/procthor-10k) supports JSON, JSONL and gzip.
  The converter reconstructs orthogonal rooms, shared walls, openings and glazed windows.
  It places approximate boxes for common furniture classes. It omits nested clutter and
  unrecognized objects. The manifest counts represented and omitted top-level objects.
  Boolean operations reconstruct the connected air volumes for Auralis.
- [ReplicaCAD](https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset) requires the
  original folder structure including stages, object configs, GLBs and URDFs. Pass
  `--root` if the scene file is outside the standard tree. The importer interprets
  Habitat wxyz transforms and freezes articulated visuals at their rest poses. The tested
  staging scene was open after simplification. Its survey run checks rendering only.
  Review the [dataset licence](https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset/blob/main/LICENSE.txt)
  before reuse. No source assets are included in this repository.
