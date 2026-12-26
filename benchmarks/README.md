# Sensor validation

Run from the repository root with Isaac Sim 6.3, Isaac Lab 3.1 and Auralis.
The examples use a four-channel G1 device response at 16 kHz. Supply
`runs/g1-bem.sofa` or pass the corresponding Auralis NPZ to each script.

## PhysX crossing

The demo imports `Walker` from the separate `auralis-policy` package.
It needs the SONIC and G1 assets under `runs/phase13/`. Rendering also
requires the animated `runs/phase24/Factory.usdc` and FFmpeg.

```sh
python -m examples.crossing
python -m examples.physical
python -m examples.physical --silent --output runs/silent
python -m examples.physical_render
```

PhysX advances at 500 Hz, audio and motor control at 50 Hz, planning at
5 Hz. The controller brakes on smoothed array RMS and resumes after the
level falls below 52% of its peak for 35 blocks. It handles one crossing.
The source is synthetic. The field includes the floor and partition.
RTX replays the resulting joint states with the warehouse scenery.

## Throughput

```sh
python -m examples.crossing --length .045 --output runs/short.npz
for n in 1 16 256 1024 4096; do
    python benchmarks/scale.py "$n" runs/crossing.npz runs/g1-bem.sofa
    python benchmarks/scale.py "$n" runs/short.npz runs/g1-bem.sofa --order 1 --output runs/lite
done
python benchmarks/render.py runs/crossing.npz runs/g1-bem.sofa
```

One source, four microphones, 320 samples per block, 10 warmups and 100
timed updates. The Lab benchmark times synchronized scene updates with
controlled head poses. It excludes robot physics, cameras and training.
The standalone renderer uses CUDA events. The two timings cover different work.

Median / p95 in milliseconds from one run with the G1 BEM response.

| Envs | A6000 Lab, order 2, 120 ms | A6000 Lab, order 1, 45 ms | H100 NVL renderer, order 2, 120 ms |
| ---: | ---: | ---: | ---: |
| 1 | 0.96 / 0.97 | 0.93 / 0.94 | 0.26 / 0.26 |
| 16 | 1.06 / 1.07 | 0.98 / 0.98 | 0.30 / 0.30 |
| 256 | 2.76 / 2.77 | 1.77 / 1.78 | 0.80 / 0.80 |
| 1024 | 7.94 / 7.96 | 4.35 / 4.41 | 2.30 / 2.33 |
| 4096 | 29.64 / 29.73 | 15.26 / 15.32 | 9.22 / 9.25 |

## Acoustics

Run `python -m pytest -qs tests/test_physics.py` for direct arrivals,
floor reflections, distance loss, Doppler, moving obstacles and array checks.

Use `proxy=True` to replace USD geometry with boxes. `bounds=(lo, hi)`
selects intersecting objects in metres, Z up. `min_size` filters small details.
Live obstacles use `scene.add_obstacle(path, loss_db=18)` and apply a
broadband loss when the segment intersects their oriented bounds.
The viewport guide shows this segment. For offline geometry changes,
`auralis_isaac.motion.render_motion(scene, times, geometry_times=keys)`
uses Auralis room snapshots and trajectories in seconds with one point receiver.

Array calibration accepts an NPZ with `fs` and `fir[channels, taps]`.
Pass an Auralis `Microphone` as `electronics` to simulate noise and conversion.
Align the audio block with the control period to avoid one block of buffering.
