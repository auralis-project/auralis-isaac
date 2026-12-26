# Examples

Run from the repository root.

## Microphone array

Build a two-channel array from [sphere.urdf](sphere.urdf).

```sh
python -m examples.sphere
```

## Warehouse

The G1 switches to a recorded braking sequence when the forklift sound
crosses the microphone threshold. Toggle the motor to compare runs.

```sh
python -m examples.warehouse runs/phase24/Factory.usdc
```

The animated `Factory.usdc` is separate from the repo. Add `--headless`
to export USD, WAV and MP4 files to `runs/warehouse/` with FFmpeg.

For an Isaac Lab sensor example, see [lab_smoke.py](../tests/lab_smoke.py).
